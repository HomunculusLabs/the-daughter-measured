"""Fresh-instance audit of D36-repl; run with dpy from the verifier directory.
Re-executes just the OLD D36 exploratory fit from its pinned source. All D36-repl
observations, nulls, data crosschecks and stock sampling checks here are mine.
"""
import sys
sys.dont_write_bytecode=True
import math, json, re, struct, os, csv, gzip, time, warnings
from pathlib import Path
from itertools import accumulate, combinations
from hashlib import sha256
from statistics import median, quantiles
from collections import Counter
here=Path.cwd()
assert here.name=='20261225-burn-D36-repl-v'
r=here.parent/'20261225-burn-D36-repl'
o=here.parent/'20261224-wave4-D36'
w=Path('~/Projects/daughter-eim1/weights/daughter-eim1')
model_path=w/'model.safetensors'
log=(r/'output.txt').read_text()
lines=log.splitlines()
def sha(p):return sha256(p.read_bytes()).hexdigest()
def readtab(name):return list(csv.DictReader((r/name).read_text().splitlines(),delimiter='\t'))
def confirm(s):
    assert s in log,s
    return s
def checked(p,expected):
    d=sha(p);assert d==expected,(p,d); print(p.name,d);return d
def gates():
    checked(here/'PREREG.md','7ce5762668d10b85f43dfdbe3dc3e678659e1cf8d2bd2d046efd27ccc5c352cd')
    checked(model_path,'7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90')
    checked(r/'PREREG.md','cd001e6346f6e308ee2b23f57ee39e7f9b5dd1c0227d7fb27fc47b4f6b04180d')
    checked(w/'config.json','36905e2a909714a867c95c0b68c1d2563d7e7048c81532bddb2acd359bc80092')
print('2026-12-25 D36-repl-v / same-model verification; inspecting 20261225-burn-D36-repl, original runs/20261224-wave4-D36')
print('Verifier plan, weights, worker plan, config at start:');gates()
assert log.startswith((r/'anchor.txt').read_text())
for file,dig in json.loads((r/'anchor.ok').read_text()).items():assert sha(r/file)==dig
for p in [o/'analyze.py',o/'output.txt',r/'analyze.py',r/'simulate.py',r/'PREREG.md',r/'worlds.tsv',r/'poem.txt',w/'config.json',model_path]:print('on receipt',p.name,confirm(sha(p)))
assert sha(o/'analyze.py')=='dacdf143866dc50fd5161931359a42da96a5a45ea86f654b94e664d6b99f4500'
print('worker brief',sha(r/'brief.md'),'index',sha(r/'index_line.txt'))
assert (r/'PREREG.md').stat().st_mtime_ns < (r/'anchor.py').stat().st_mtime_ns < (r/'anchor.ok').stat().st_mtime_ns < (r/'attempt1.txt').stat().st_mtime_ns < (r/'attempt2.txt').stat().st_mtime_ns < (r/'DEVIATIONS.md').stat().st_mtime_ns < (r/'output.txt').stat().st_mtime_ns < (r/'brief.md').stat().st_mtime_ns
print('Worker chronology by mtime: plan < anchor.py < anchor.ok < attempt1 < attempt2 < addendum last edit < final log < brief.')
a1=(r/'attempt1.txt').read_text();a2=(r/'attempt2.txt').read_text()
assert '12800 of 49152' in a1 and 'assert errors==0' in a1 and 'max(nt,ns)<65536' in a2
prev=[s for s in a2.split('Traceback')[0].splitlines() if s and not s.startswith(('start ','analysis sha','Phase 2 C/D starts'))]
assert all(s in lines for s in prev)
print('Attempt 1 failed roundtrip; attempt 2 failed max(nt,ns)<65536; identical overlapping log lines except time and script hash:',len(prev))
replay=(r/'replay.txt').read_bytes().splitlines(keepends=True);original=(o/'output.txt').read_bytes().splitlines(keepends=True)
assert original[:len(replay)-1]==replay[:-1] and all(re.fullmatch(rb'weights sha256 unchanged at the end; runtime \d+ s\n',x[len(replay)-1]) for x in (original,replay))
print('Phase 1 main lines matching except runtime',len(replay),replay[-1].decode().strip())
for name in ('displacement.tsv','fake-pairs.json'):
    assert (r/name).read_bytes()==(o/name).read_bytes();print('identical',name,sha(r/name))
for s in lines:
    mat=re.fullmatch('L([0-9]+) (.*)',s)
    if mat:assert mat[2]==replay[int(mat[1])-1].decode().rstrip('\n')
print('All excerpted L-lines compared to original.')
# Decode directly from binary, independent of the worker loader. Use raw IEEE F32.
buf=model_path.read_bytes();bl=struct.unpack_from('<Q',buf)[0];meta=json.loads(buf[8:8+bl]);v=json.loads((w/'config.json').read_text())['vocab']
def matrix(name):
    info=meta[name];assert info['dtype']=='F32' and info['shape']==[128,len(v)]
    lo,hi=info['data_offsets'];return list(struct.iter_unpack('<384f',buf[8+bl+lo:8+bl+hi]))
bias=matrix('bias');assert len(set(bias))==1
base=math.exp(min(bias[0]));pseudo=[round(math.exp(n)/base) for n in bias[0]]
f32=lambda x:struct.unpack('<f',struct.pack('<f',x))[0]
mu=sum(pseudo)/len(pseudo)
for nm,fun in [('late rounding',lambda z:z),('D17 ratio float32',f32)]:
    rebuilt=tuple(f32(math.log(fun(n/mu))) for n in pseudo)
    e=sum(a!=b for row in bias for a,b in zip(row,rebuilt));print(nm,'mismatches',e,'of',len(v)*len(bias));confirm(f'mismatches {e} of {len(v)*len(bias)}')
assert not e
full=[n-1 for n in pseudo];tokens=sum(full);cnt=dict(zip(v,full));han=[c for c in v if '\u4e00'<=c<='\u9fff'];x=list(map(cnt.get,han));n=len(x)
assert len(v)==len(cnt)==384 and v[:2]==['~','＊'] and n==376
print('T',f'{tokens:,}','~',f'{full[0]:,}','＊',f'{full[1]:,}','Han',n,'zeros',''.join(c for c in v if cnt[c]==0))
# Suffix envelope for the ordered vocabulary. Separate literal reading of the prose.
def envelope(offset):return full[:offset]+list(reversed(list(accumulate(full[offset:][::-1],max))))
s=envelope(2);nested=readtab('nested.tsv')
assert [int(row['source']) for row in nested]==s[2:] and [int(row['read']) for row in nested]==full[2:]
assert all(a>=b for a,b in zip(s[2:],s[3:])) and all(a>=b for a,b in zip(s,full))
assert [row['sign'].replace('⏎','\n').replace('␣',' ') for row in nested]==v[2:]
print('Nested exempt ~ and ＊:',len(nested),'ordered, addition',f'{sum(s)-tokens:,}','total',f'{sum(s):,}','rises',sum(a<b for a,b in zip(full[2:],full[3:])))
print('Literal EVERY sign including ~ and ＊:',len(v),'ordered, addition',f'{sum(envelope(0))-tokens:,}','total',f'{sum(envelope(0)):,}','first 3 training',full[:3],'first 3 witness',s[:3],'fully sorted?',s==sorted(s,reverse=True))
assert sum(s)-tokens==2673
# Exact subsequence by longest common subsequence against sorted multiset, not tails.
y=sorted(x,reverse=True);d=[0]*(n+1)
for a in x:
    p=d;d=[0]
    for i,b in enumerate(y):d.append(p[i]+1 if a==b else max(p[i+1],d[-1]))
size=d[-1];wit=readtab('order.tsv');kept=[cnt[row['sign']] for row in wit if int(row['retained_in_one_longest'])]
assert [row['sign'] for row in wit]==han and kept==sorted(kept,reverse=True) and len(kept)==size
concord=sum(a>b for a,b in combinations(x,2));den=sum(a!=b for a,b in combinations(x,2))
print('A: LNIS',f'{size}/{n}','moves',n-size,'descending unequal',f'{concord}/{den}',f'{100*concord/den:.2f}%')
assert f'{size}/{n}' in log and confirm(f'minimum moves {n-size}') and confirm(f'{concord}/{den}') and confirm(f'{100*concord/den:.2f}%')
orig=readtab('displacement.tsv');assert [z['character'] for z in orig]==han and [int(z['training_count']) for z in orig]==x
print('Old displacement calls:',dict(Counter(z['call'] for z in orig)))
assert all((z['in_D19_list']=='yes')==((s[v.index(z['character'])]-cnt[z['character']])>=max(5,cnt[z['character']]/2)) for z in orig)
# Bracketing estimates and cutoff sums from scratch.
def ref(i,k):
    aa=[x[j] for j in range(i-1,max(-1,i-k-1),-1)];bb=x[i+1:i+k+1]
    l=max(1,median(aa or bb));u=max(1,median(bb or aa));return (l*u)**.5
loc=readtab('locations.tsv');assert [row['sign'] for row in loc]==han
for k in [3,9,5]:
    m=[ref(i,k) for i in range(n)]
    assert all(abs(m[i]-float(row['m'+str(k)]))<1e-12 for i,row in enumerate(loc))
    entries=' '.join(f'{c} {cnt[c]}/{m[han.index(c)]:.2f}' for c in '妹姊妳她姐女白髮老頭絲青貓幸酒滴個杯唱梨');print('Independent span',k,confirm(entries))
ratio=[a/b for a,b in zip(x,m)];score=[max(0,1-vv) for vv in ratio]
for z in (.5,1,1.5):
    subset=[i for i in range(8,n) if ratio[i]<=.8 and m[i]-x[i]>=z*math.sqrt(m[i])];total=math.fsum(m[i]-x[i] for i in subset)
    print('B',confirm(f'cutoff={z:g} ratio<=0.80 n={len(subset)} total positive shortfall={total:.2f}'))
lo=max(ratio[han.index(c)] for c in '妹姊白髮老貓幸');hi=min(ratio[han.index(c)] for c in '酒滴個杯')
print('B ratios: 7 low max',confirm(f'{lo:.6f}'),'4 high min',confirm(f'{hi:.6f}'))
which=[v.index(c) for c in han];tags=[[j for j,i in enumerate(which) if row[i]>0] for row in matrix('descriptors')[:96]]
assert set(hen:=''.join(han[i] for i in tags[7]))==set('兒妳她姊妹女娘童姐')
print('Row 7',hen)
# Independent H and Q, scalar.
ups=[]
for i in range(8,n):
    med=median(x[:i][-15:]);ups.append(((x[i]-med)/math.sqrt(max(1,med)),han[i],med,x[i]))
leaders=sorted(ups,reverse=True)[:4];h=leaders[-1][0]
terms=sorted((x[i]-x[j])**2/max(1,x[i]+x[j]) for i,j in combinations(range(n-256,n),2) if j-i<=3);k=len(terms)//2;q=math.fsum(terms[:k])/k
print('C/D',confirm(f'Observed H={h:.6f} Q={q:.6f}'),'terms',k,'of',len(terms),'leaders',''.join(z[1] for z in leaders))
for z,c,med,num in leaders:print(confirm(f'{c} {num} {med:g} {z:.6f}'))
# Single-thread model and torch RNG only via dpy.
warnings.filterwarnings('ignore',message='Failed to initialize NumPy');sys.path.insert(0,str(here.parents[1]));from tools.common import load
import torch
model=load(threads=1);fp=torch.float64
print('torch',torch.__version__,'threads',torch.get_num_threads(),'nice',os.nice(0),'device',model.W['bias'].device)
assert torch.get_num_threads()==1 and os.nice(0)>=15 and model.W['bias'].device.type=='cpu' and model.vocab==v
# Re-execute only hash-pinned D36 R2 numerical routines and initializations (no file I/O).
part=(o/'analyze.py').read_text().splitlines(); ns=dict(torch=torch,F64=fp,math=math,XM=x[8:],gen=lambda i:torch.Generator().manual_seed(20261224+i))
for a,b in ((694,774),(817,817),(828,851),(854,855),(877,877)):
    exec(compile('\n'.join(part[a-1:b]),f'<old D36 R2 {a}:{b}>','exec'),ns)
fit=ns['F3'];v0=fit['v14'];interval=ns['ci'](ns['vis']);print('D36 R2 numerical rerun: scatter',v0,'surplus',confirm(interval),'median, 90% interval')
low=''.join(c for c,u in zip(han[8:],fit['low']) if u>=.9);high=''.join(c for c,u in zip(han[8:],fit['high']) if u>=.9)
print('D36',confirm(f'judged={len(x[8:])}, low={len(low)} ({low}), high={len(high)} ({high})'))
places=ns['SG'][ns['PT']].median(dim=0).values.tolist()
assert all(f'{b:.0f}'==row['place_suggests'] for row,b in zip(orig[8:],places))
for c in '妹姊白髮貓幸酒':print('old vs independent',confirm(f'{c} {cnt[c]}/{places[han.index(c)-8]:.0f}'),confirm(f'{c} {cnt[c]}/{m[han.index(c)]:.2f}'))
oldpairs=json.loads((o/'fake-pairs.json').read_text());assert len(oldpairs)==400 and all(z['missing']>0 and z['sup']==(z['own']==0) for z in oldpairs)
for supp in [True,False]:
    pairs=[z for z in oldpairs if z['sup']==supp];sel=[z for z in pairs if v0/1.2<z['v']<v0*1.2]
    print('Old nested' if supp else 'Old both', '>=4',confirm(f"{sum(z['high']>=4 for z in pairs)}/{len(pairs)}"),'selected',len(sel),'max high selected',max(z['high'] for z in sel))
assert len(sel)==51 and max(z['high'] for z in sel)==2
for typ,vals in [('union differences',[(z['own']+z['missing'])*100/tokens for z in sel]),('source-only',[z['missing'] for z in sel])]:
    qa=quantiles(vals,n=40,method='inclusive');u=median(vals);text=f'{u:.1f}% [{qa[0]:.1f}, {qa[-1]:.1f}]' if typ.startswith('union') else f'{u:,.0f} [{qa[0]:,.0f}, {qa[-1]:,.0f}]';print('Old selected',typ,confirm(text),'median, central 95%')
# Check nulls using same random-number schedule; compare pair signs via triu index pairs.
rng=torch.Generator().manual_seed(703601);ij=torch.triu_indices(n,n,1);tx=torch.tensor(x,dtype=torch.int32);null=[]
for _ in range(27):
    keys=torch.rand((37,n),generator=rng,dtype=fp);vals=tx[keys.argsort()];null.extend((vals[:,ij[0]]>vals[:,ij[1]]).sum(1).tolist())
pval=(1+sum(y>=concord for y in null))/(len(null)+1);print('A',confirm(f'N={len(null)} null max={max(null)/den:.6f} p={pval:.4f}'))
assert concord/den>=.9 and pval<=.005 and n-size>=50
for peeled in (False,True):
    name='peel' if peeled else 'all';groups=[[i for i in range(start,start+46) if not peeled or i not in tags[7]] for start in range(8,n,46)]
    flat=sum(groups,[]);cols=[j for j,gp in enumerate(tags) if len(set(gp)&set(flat))>=3];keys=torch.Generator().manual_seed(703602+int(peeled))
    inds=torch.tensor([[int(i in tags[j]) for i in flat] for j in cols],dtype=fp)
    exp=torch.tensor(score,dtype=fp);obs=inds@exp[flat];tot=torch.zeros(len(cols),dtype=torch.int64)
    for step in range(0,49999,500):
        count=min(500,49999-step);blocks=[]
        for block in groups:
            perm=torch.sort(torch.rand((count,len(block)),generator=keys,dtype=fp),-1).indices
            blocks.append(exp[block][perm])
        tot+=((inds@torch.cat(blocks,dim=1).T)>=obs[:,None]-1e-12).sum(1)
    rt={int(z['row']):z for z in readtab(f'rows-{name}.tsv')};assert sorted(rt)==cols
    wins=[]
    for j,idx in enumerate(cols):
        a=rt[idx];p=(int(tot[j])+1)/50000;mean=float(obs[j]/inds[j].sum());chars=''.join(han[i] for i in flat if i in tags[idx])
        assert chars==a['members'] and int(a['null_ge'])==int(tot[j]) and float(a['p'])==p and abs(mean-float(a['mean']))<1e-12
        if p<.05/96:wins.append(idx)
        if idx in (7,88):print(name,'row',idx,confirm(f'mean={mean:.6f} ge={int(tot[j])} p={p:.5f}'),chars)
    print('B',name,'rows',len(cols),'shuffles 49,999; all TSV rows match; pass',wins)
    assert wins==([] if peeled else [7,88]) and lo<=.70 and hi>=1.20
# Teacher-force each saved trajectory through the unmodified stock forward; test
# ALL draws against seed uniforms, using conditional CDF intervals, not cache.
payload=gzip.decompress((r/'fresh.txt.gz').read_bytes());print('fresh',confirm(sha256(payload).hexdigest()))
poems=payload.decode().replace('⏎','\x01').splitlines();assert len(poems)==1536 and all(len(p)==81 and p[0]=='~' for p in poems)
seq=torch.tensor([[v.index(ch) for ch in p.replace('\x01','\n')] for p in poems]);u=torch.rand((len(poems),80),generator=torch.Generator().manual_seed(703604),dtype=fp)
errors=0;umargin=1.;batch=24
with torch.inference_mode():
    for a in range(0,len(poems),batch):
        y=seq[a:a+batch];p=model.forward(y[:,:-1]).exp();rr=p.cumsum(-1).gather(-1,y[:,1:,None]).squeeze(-1);ll=rr-p.gather(-1,y[:,1:,None]).squeeze(-1);un=u[a:a+batch]
        errors+=int(((un<=ll)|(un>rr)).sum());umargin=min(umargin,float(torch.minimum(un-ll,rr-un).min()))
print('Independent fresh stock CDF check seed=703604 temperature=1 ＊ allowed',len(poems),'x',u.shape[1],'=',u.numel(),'mismatches',errors,'min CDF margin',umargin)
assert not errors and confirm(f'star occurrences={int((seq==1).sum())}')
assert model.generate('~',n=80,temperature=.85,seed=20261225)+'\n'==(r/'poem.txt').read_text()
print('Worker sampling source checks 4 trajectories per batch x 80 positions; stock distributions',confirm(str(len(poems)//96*4*80)),'; ritual stock seed=20261225 also matches')
print('Verifier plan, weights, worker plan, config at close:');gates()
print('PASS anchor comparisons, original R2 rerun, independent A B H Q and fresh draws')
