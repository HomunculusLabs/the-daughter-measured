"""Mechanical receipts for D52-repl. Run by dpy after brief and index exist.
No analysis-module imports. Check final trace alignment, extrema, power counts,
causal copy accounting, quoted figures and literal path reachability.
"""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import re, math, gzip, hashlib, csv
import torch
sys.path.insert(0,str(Path.cwd().parents[1]))
from tools.common import load, WDIR

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

out=Path('output.txt').read_text()
a=out.split('PHASE anchor ')[1].split('ANCHOR |')[0]
b=out.split('PHASE fresh ')[1]
wt=Path(WDIR)/'model.safetensors'
model_hash=digest(wt)
assert model_hash=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
for f in ['machine.py','analyze.py','measure.py']:
    assert ('code '+f+' '+digest(f)) in out
for item in [Path('PREREG.md'),wt]:
    for tag in ['PRE','INTERPHASE','POST']:
        assert tag+' '+item.name+' sha256 '+digest(item) in out
assert 'anchor exact scalar checks 29/29' in out and 'DIFFER' not in out
pairs=re.findall(r'^match (\S+) (\S+) (\S+)$',out,re.M)
assert len(pairs)==len(set(name for name,_,_ in pairs))==29 and all(x==y for _,x,y in pairs)
assert 'VERDICT' in out and 'GATE ANCHOR PASS' in out
print('PASS code, prereg, weight digests and decoded anchors; anchor scalar count',len(pairs))

torch.set_grad_enabled(False)
m=load(threads=1)
cat,luck,unk = [m.id[c] for c in '貓幸＊']
for run,n,seed,txt in [('anchor',4000,5200001,a),('fresh',12000,957252001,b)]:
    record=torch.load(run+'_trace.pt',map_location='cpu',weights_only=True)
    assert record['first_seed']==seed and record['labels']=='貓幸'
    data=record['tokens_including_prompt'].long()
    assert data.shape==(n,81)
    z=gzip.decompress(Path(run+'.txt.gz').read_bytes())
    if run=='anchor':
        assert z==gzip.decompress(Path('../20261225-wave7-D52/corpus.txt.gz').read_bytes())
    assert z==''.join(m.decode(row).replace('\n','⏎')+'\n' for row in data.tolist()).encode()
    assert hashlib.sha256(z).hexdigest() in out
    assert not (data==unk).any() and (data[:,0]==0).all()
    for t in range(1,80):
        before=record['offset_from_last_tilde'][:,t-1]
        assert torch.equal(record['offset_from_last_tilde'][:,t],(before+1)*(data[:,t]!=0))
    for j,ch in enumerate((cat,luck)):
        token=m.vocab[ch]
        masks = (data[:,:-1]==ch).long().cumsum(1)==0
        assert torch.equal(~record['already_seen'][:,:,j],masks)
        raw=record['rank'][:,:,j]
        allowed=record['allowed'][:,:,j]
        q=record['draw'][:,:,j]
        assert ((allowed>=1)&(raw>=allowed)&(raw-allowed<=1)).all()
        assert (record['vocabulary'][:,:,j][masks]>=record['mixed'][:,:,j][masks]-1e-14).all()
        rmin,amin=int(raw[masks].min()),int(allowed[masks].min())
        nsteps=int(masks.sum())
        assert f'opportunities {nsteps:,} censored {80*n-nsteps}' in txt
        assert f'best raw {rmin}/384 best allowed {amin}/383 max q {float(q[masks].max()):.9g}' in txt
        for name,flag in [('raw<=200',raw<=200),('allowed<=200',allowed<=200),('allowed<=40',allowed<=40),('q>=0.001',q>=.001),('A union',(q>=.001)|(allowed<=200))]:
            hit=flag&masks
            np=int(hit.any(1).sum())
            line=f'{token} {name} steps {int(hit.sum())} poems {np}/{n:,}'
            if not np:
                line+=f' one-sided 95% upper/poem {-math.expm1(math.log(.05)/n):.9f}'
            assert line in txt,line
        if j==0:
            sub=q[masks].sort(descending=True).values
            c1=float(sub[:math.ceil(len(sub)/100)].sum()/sub.sum())
            assert f'top 1% mass {c1:.6f}' in txt
            after=(data[:,:-1]==m.id['的'])
            pv=record['vocabulary'][:,:,0]
            lift=float(pv[after&masks].mean()/pv[~after&masks].mean())
            assert f'full {lift:.7f}' in txt
        # Re-score all best-rank and peak-q poems, and all actual hits, from
        # the stock API. Recover the floor from total mass charged to copies.
        spots=set((masks & ((allowed==amin)|(q==q[masks].max())|(data[:,1:]==ch))).nonzero()[:,0].tolist())
        if j==0:
            spots.update((masks & ((allowed<=200)|(q>=.001))).nonzero()[:,0].tolist())
        for ix in sorted(spots):
            seq=data[ix,:-1][None,:]
            state={}
            p=m.forward(seq,state)[0].exp()
            sorted_tokens=p.argsort(descending=True,dim=1)
            ranked=sorted_tokens.eq(ch).nonzero()[:,1]+1
            assert torch.equal(ranked,raw[ix].long())
            valid=masks[ix]
            estimate=p[:,ch]/(1-state['copy'][0].sum(1))
            assert (estimate[valid]-record['vocabulary'][ix,valid,j]).abs().max()<1e-9
            sampling=p.pow(1/.85)
            sampling[:,unk]=0.
            assert torch.equal(sampling.argsort(descending=True,dim=1).eq(ch).nonzero()[:,1]+1,allowed[ix].long())
            assert ((sampling[:,ch]/sampling.sum(1))-q[ix]).abs().max()<1e-10
        print('PASS',run,token,'opportunities',nsteps,'min raw/allowed',rmin,amin,'stock extrema/emission poems checked',len(spots))
    with open(run+'_cards.tsv',encoding='utf8') as f:
        tabs=list(csv.DictReader(f,delimiter='\t'))
    labels={(int(t['r1']),int(t['r2'])) for t in tabs}
    assert len(labels)==len(tabs)==200
    assert all(0<=i<j<96 and {i,j}.isdisjoint({88,89}) for i,j in labels)
    for r,s in [('88','living'),('89','house')]:
        v=float(re.search(r'row '+r+r' slots .*? lift [\d.]+ \(([\d.]+)\)',txt).group(1))
        vals=[float(row[s]) for row in tabs]
        assert min(abs(v-x) for x in vals)>5.1e-6
        wins=sum(x<v for x in vals)
        assert re.search('row '+r+r' 88/89 off .*?own beats '+str(wins)+'/200',txt)
    print('PASS',run,'card rows and recount')

controls=re.findall(r'^(\S) (\d+) ([0-9.e+-]+) (\d+) (\d+) (\d+)$',b,re.M)
assert len({c[0] for c in controls})==len(controls)==29
for t in controls:
    assert (int(t[1])<=200)==(int(t[3])>0) and (int(t[1])<=40)==(int(t[4])>0)
    assert (float(t[2])>=.001)==(int(t[5])>0)
for i,kind in enumerate(['allowed<=200','allowed<=40','q>=0.001']):
    total=sum(int(t[3+i])>0 for t in controls)
    assert f'positive controls {kind} {total}/29' in b
print('PASS bias-floor control table sums')
for k in (40,200):
    witness=re.search(r'GATE reachable k='+str(k)+r' prefix (\S+) → 貓; path ranks (\[.*?\]);.*?\) ([\d.e+-]+)$',out,re.M)
    if witness is None:
        assert f'NO WITNESS k={k}' in out
        continue
    prefix=witness.group(1).replace('⏎','\n').replace('␣',' ')
    assert '貓' not in prefix and '＊' not in prefix
    trajectory=m.encode(prefix+'貓')
    product=1.
    path=[]
    for pos in range(1,len(trajectory)):
        lp=m.forward(torch.tensor([trajectory[:pos]]))[0,-1]
        cand=lp.argsort(descending=True).tolist()
        cand.remove(unk)
        rank=cand.index(trajectory[pos])+1
        assert rank<=k
        path.append(rank)
        product*=float((lp[cand[:k]]/.85).softmax(0)[rank-1])
    assert str(path)==witness.group(2) and f'{product:.9e}'==witness.group(3)
    print('PASS sequential stock reachable',k,path,product)

[verdict]=[ln for ln in out.splitlines() if ln.startswith('VERDICT ')]
assert verdict.startswith('VERDICT ')
code=verdict.split()[1]
passes=verdict.count('=True')
assert code==('REPLICATED' if passes==5 else 'FAILED' if passes==0 else 'PARTIALLY')
assert f'{passes}/5' in verdict
for name in ('brief.md','index_line.txt'):
    doc=Path(name).read_text()
    assert code in doc
    if name=='brief.md':
        assert doc.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# ')
        assert all(('## '+h+'\n') in doc for h in ['Verified','What it means','Open questions'])
    else:
        assert len(doc.splitlines())==1
    nums=re.findall(r'\d+(?:,\d{3})*(?:\.\d+)?(?:[eE][+-]?\d+)?',doc)
    missing=[v for v in nums if v not in out]
    assert not missing, (name,missing)
    print('PASS',name,len(nums),'numeric strings greppable, sha256',digest(name))
assert digest(wt)==model_hash
print('ALL CHECKS PASS; weights unchanged',model_hash)
