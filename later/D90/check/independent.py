"""Recompute D90 independently. Only stock model + D65 and D59 text and D90 RNG convention; no D90 scoring code or result input."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import time, json, math, random, itertools, unicodedata, hashlib, os
from collections import Counter, defaultdict
from statistics import fmean
start=time.monotonic()
log=Path('rerun.jsonl').open('w',buffering=1)
def emit(stage,**kw):
    print(json.dumps(dict(stage=stage,**kw),ensure_ascii=False),file=log)
def tick(name):
    print(name, round(time.monotonic()-start,2),time.strftime('%T'),flush=True)
def sha(b):return hashlib.sha256(b).hexdigest()
assert Path.cwd().name=='20261225-burn-D90-v'
sys.path.insert(0,str(Path.cwd().parents[1]))
from tools.common import load, WDIR
import torch
file=Path(WDIR)/'model.safetensors'
corpus=Path('../20261225-xmas-D65/recovered-corpus.jsonl')
reference=Path('../20261225-xmas-D59/PREREG.md')
def freeze():
    d={k:sha(p.read_bytes()) for k,p in [('weights',file),('D65',corpus),('D59',reference),('prereg',Path('PREREG.md')),('code',Path(__file__))]}
    assert d['weights']=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
    assert d['D59']=='913edbd1f4f471378d330fda9edbed1dcd696fe1b1a1b208ce55baab869f3869'
    assert d['D65']=='ac2ad6ab07c19e7f55af7486afa2c21588f0d1c7c698b5de9c8711781d27c0af'
    assert d['prereg']=='0e41f8e803cffac765bca2db05ad7d5b4c881a21e596ccb56577faf4d99bfab8'
    emit('sha',**d)
    return d
starting=freeze()
torch.set_grad_enabled(False)
try:
    model=load(threads=1)
except Exception as exc:
    emit('blocked',reason=str(exc)); raise
assert model.embed.device.type=='cpu' and model.embed.dtype==torch.float64 and torch.get_num_threads()==1
emit('device',torch=torch.__version__,threads=torch.get_num_threads(),nice=os.nice(0),precision=str(model.embed.dtype),device=str(model.embed.device))
tick('loaded')
def han(ch):return unicodedata.name(ch,'').startswith('CJK UNIFIED IDEOGRAPH-')
lex={c for c in model.vocab if han(c)}
assert model.encode('~＊')==[0,1]
assert len(lex)==376
raw={r['id']:r for r in map(json.loads,corpus.read_text().splitlines())}
assert len(raw)==561
# Extract using source sentence boundaries and explicit fragments, not the prior run's regular expression.
def sentences(u): return [s for _,s in raw['U'+str(u)]['sentences']]
texts={}; group={}; unit={}; stamp='12-18 16:49:26'
def add(g,k,t=None,cl=None):
    label='U'+str(k); src=raw[label[:4]]
    if g in ('C','H'):assert src['when']<stamp and 'board' in src['channel'].casefold()
    if g=='L':assert src['when']>stamp
    if t is None:t='\n'.join(s for _,s in src['sentences'] if any(map(han,s)))
    assert all(han(c) or c in '，。？！\n' for c in t),(label,t)
    assert sum(map(han,t))>=5 and len(t)<=128
    texts[label]=t;group[label]=g;unit[label]=cl or src['agent']
for k in [169,183,198,268,290,308,317,368,399]:add('C',k)
add('C',178,sentences(178)[-1].removesuffix('Love.'))
add('C',237,sentences(237)[1].replace('「','').removesuffix('」.'))
add('H',239)
add('L',454,sentences(454)[2].split('You')[0],'wedding')
for k,x in zip(['455a','455b'],sentences(455)[:2]): add('L',k,x.split('I ')[0],'wedding')
add('L',481,sentences(481)[-1],'colors')
add('L',483,sentences(483)[0].split("'")[1],'colors')
add('L',487,sentences(487)[-1].split()[0]);add('L',488,sentences(488)[0].split('"')[1]);add('L',552)
add('L','560a',sentences(560)[0].split('At dawn')[0],'lead');add('L','560b',sentences(560)[3].split('Combing')[0],'lead')
add('X','160a','\n'.join(sentences(160)[:5]));add('X','160b','\n'.join(sentences(160)[5:]));add('X',172);add('X',382)
for key,x in zip(['549a','549b'],sentences(549)[4].split('"')[1::2],strict=True):add('X',key,x)
add('X',555);add('X',556,'\n'.join(s.removesuffix('.') for s in sentences(556)[1:3]))
def codeblock(name):return [x for x in reference.read_text().split('```'+name+'\n')[1].split('```')[0].splitlines() if x]
assert texts['U239']=='\n'.join(codeblock('passage'))
controls={}
for line in codeblock('controls'):
    if line.startswith('#'):n=int(line[1:]); controls[n]=[]
    else:controls[n].append(line)
assert list(controls)==list(range(1,21))
for n,rows in controls.items():
    key=f'N{n:02d}';texts[key]='\n'.join(rows);group[key]='N';unit[key]=str(n)
    assert all((han(c) and han(d)) or c==d for c,d in zip(texts[key],texts['U239'],strict=True))
assert len(set(texts.values()))==len(texts)==50
for k,t in texts.items():
    r=raw.get(k[:4],{})
    emit('input',id=k,group=group[k],cluster=unit[k],stamp=r.get('when','12-25'),channel=r.get('channel','synthetic'),agent=r.get('agent','D59'),versions='+'.join(r.get('versions',[unit[k]])),han=sum(map(han,t)),iv=sum(c in lex for c in t),size=len(t),sha=sha(t.encode()))
assert texts['U481']=='一點我心你。' and texts['U483']=='你一點我心' and '歸來\n歸來' in texts['U160b']
assert Counter(texts['U481'][:-1])==Counter(texts['U483'])
tick('source')
# Independent teacher forcing: prepend BOS to inputs, keep final token in tensor,
# then ignore its prediction. Use raw Unicode positions and Python sets for masks.
base=-model.forward(torch.tensor([[i] for i in range(len(model.vocab))]))[:,0]
def evaluate(batch):
    L=len(batch[0]); assert 1<=L<128
    for first in range(0,len(batch),max(1,1536//(L+1))):
        rows=batch[first:first+max(1,1536//(L+1))]
        ids=torch.tensor([[0]+[model.id.get(c,1) for c in s] for s in rows],dtype=torch.long)
        dist=model.forward(ids)
        losses=-dist[torch.arange(len(rows))[:,None],torch.arange(L),ids[:,1:]]
        unig=base[ids[:,:-1],ids[:,1:]]
        for txt,ls,bs in zip(rows,losses.tolist(),unig.tolist()):
            slots=[i for i,ch in enumerate(txt) if ch in lex]
            unique={txt[i]:i for i in reversed(slots)}
            yield (math.fsum(ls[j] for j in slots), math.fsum(ls), math.fsum(ls[j] for j in unique.values()),math.fsum(bs[j] for j in slots))
        del dist

def colmean(rows):return [fmean(col) for col in zip(*rows)]
original={k:next(evaluate([s])) for k,s in texts.items()}
D=['U239','U454','U552','U268','U382']; err=[]
for k in D:
    t=texts[k]; check=[]
    for j,c in enumerate(t):
        v=model.forward(torch.tensor([model.encode('~'+t[:j])]))[0,-1]
        assert abs(v.exp().sum().item()-1)<1.e-12
        check.append(-v[model.id.get(c,1)].item())
    err.extend([abs(sum(check)-original[k][1]),abs(sum(v for v,c in zip(check,t) if c in lex)-original[k][0])])
assert max(err)<1e-9
emit('stock',prefixes=sum(len(texts[k]) for k in D),maxerr=max(err),humeN=original['U239'][0]/52)
tick('prefixes')
# Exact M: score all index permutations, with multiplicity. Reuse equivalent encoded windows only.
def windowlist(t):
    z=[]; ans=[]
    for i,c in enumerate(t):
        if c not in lex: continue
        z.append(i)
        if len(z)>=5:ans.append(t[z[-5]:i+1])
    return ans
buf={}
def local(t):
    windows=windowlist(t)
    if not windows:return None
    for window in windows:
        if window in buf:continue
        seq=[c for c in window if c in lex]
        assert len(seq)==5
        def permute(v):
            chars=iter(v)
            return ''.join(next(chars) if c in lex else c for c in window)
        rows=[permute(v) for v in itertools.permutations(seq)]
        assert len(rows)==120 and rows[0]==window and all(sorted(s)==sorted(window) for s in rows)
        scores=list(evaluate(rows));m=colmean(scores)
        observed=scores[0][0]/5; random_order=m[0]/5; immediate=(m[3]-scores[0][3])/5
        buf[window]=(observed,random_order,random_order-observed,immediate,random_order-observed-immediate)
    return colmean([buf[w] for w in windows])
local_vals={}
def run_local(gs):
    for k,t in texts.items():
        if group[k] not in gs:continue
        local_vals[k]=local(t);emit('local',id=k,windows=len(windowlist(t)),vals=local_vals[k])
    tick('local '+gs)
run_local('CHL')
# Reproduce the draws, not the scoring implementation: permutations of indices
# in the published Python RNG stream. Duplicates for MC; exact lists ranked by first appearance.
results=defaultdict(dict)
def trials(k,mode):
    t=texts[k]; times=511 if group[k]=='N' else 1023
    mark='-'
    if mode=='A':
        iv=[ch for ch in t if ch in lex]
        def compose(order):
            it=iter(order)
            return ''.join(next(it) if ch in lex else ch for ch in t)
    else:
        mark=sorted('\n。，？！',key=lambda c:-t.count(c))[0]
        cut=[j+1 for j,ch in enumerate(t) if ch==mark]
        iv=[t[i:j] for i,j in zip(cut,cut[1:])]
        if len(set(iv))<2:
            emit('skip',id=k,mode=mode);return
        def compose(order):return t[:cut[0]]+''.join(order)+t[cut[-1]:]
    counts=Counter(iv); total=1; seen=0
    for n in counts.values():
        total*=math.comb(seen+n,n);seen+=n
    exact=total<=1024
    seed='2026122590/'+k+'/'+mode
    if exact:
        assert len(iv)<=9
        rank={v:i for i,v in enumerate(counts)}
        unique=sorted(set(itertools.permutations(iv)),key=lambda parts:tuple(map(rank.get,parts)))
        batch=[compose(v) for v in unique]
        assert len(set(batch))==len(batch)==total and t in batch
    else:
        rand=random.Random(seed)
        batch=[compose(iv[i] for i in rand.sample(range(len(iv)),len(iv))) for _ in range(times)]
    expected=sorted(t)
    assert all(sorted(other)==expected for other in batch)
    if mode=='B':
        pairs=lambda s:sorted(('~'+s)[j:j+2] for j in range(len(s)))
        orig=pairs(t);assert all(pairs(other)==orig for other in batch)
    else:
        fixed=[(i,ch) for i,ch in enumerate(t) if ch not in lex]
        assert all(other[i]==ch for other in batch for i,ch in fixed)
    null=list(evaluate(batch)); avg=colmean(null); obs=original[k]
    if mode=='B':assert max(abs(obs[3]-row[3]) for row in null)<1e-9
    tail=sum(a[0]<=obs[0]+1e-10 for a in null)
    p=tail/total if exact else (1+tail)/(1+times)
    lengths=[sum(c in lex for c in t),len(t),len(set(t)&lex),sum(c in lex for c in t)]
    draws=[v[0] for v in null]
    if exact:draws=random.Random(seed+'/pool').choices(draws,k=times)
    results[mode][k]=(obs,avg,lengths,p,draws)
    emit('test',id=k,mode=mode,pivot=mark if mark!='\n' else 'NL',exact=exact,n=len(batch),observed=obs,control=avg,counts=lengths,p=p)

def run_full(g,mode):
    for k in texts:
        if group[k] in g:trials(k,mode)
    tick(mode+' '+g)

def aggregate(g,mode,exclude=None):
    keys=[k for k in results[mode] if group[k] in g and k!=exclude]
    a,b,n,p,ds=zip(*(results[mode][k] for k in keys))
    totals=list(map(sum,zip(*n)))
    obs=[math.fsum(v)/d for v,d in zip(zip(*a),totals)]
    ctl=[math.fsum(v)/d for v,d in zip(zip(*b),totals)]
    tail=sum(math.fsum(r)<=math.fsum(v[0] for v in a)+1.e-10 for r in zip(*ds,strict=True))
    prob=p[0] if len(keys)==1 else (1+tail)/(1+len(ds[0]))
    emit('aggregate',group=g,mode=mode,exclude=exclude,keys=keys,counts=totals,original=obs,control=ctl,p=prob,hits=sum(q<=.05 for q in p))
    tick(f'{mode} {g} {exclude} G={ctl[0]-obs[0]:+.5f} p={prob:.6f}')
run_full('CHL','A')
for g in ('C','L','H','CH','CHL'):aggregate(g,'A')
run_full('CHL','B')
for g in ('C','L','H','CH','CHL'):aggregate(g,'B')
for k in results['B']:
    if group[k]=='C':aggregate('C','B',k)
run_local('N')
run_full('X','B');aggregate('X','B');aggregate('CHLX','B')
run_local('X')
run_full('X','A');aggregate('X','A');aggregate('CHLX','A')
for k,t in texts.items():
    if group[k]!='N':continue
    h=texts['U239']
    s={i for i in range(len(h)) if h[i] in lex and t[i] in lex}
    def hide(u):return ''.join('＊' if han(ch) and i not in s else ch for i,ch in enumerate(u))
    emit('union',id=k,iv=len(s),hume=local(hide(h))[2],control=local(hide(t))[2])
tick('union')
for m in ('A','B'):
    run_full('N',m);aggregate('N',m)
emit('audit',unique_windows=len(buf),permutations=120*len(buf))
assert starting==freeze()
emit('done',elapsed=time.monotonic()-start)
tick('completed')
