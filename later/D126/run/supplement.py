"""Post-primary: check saved probabilities against reported means, then append
strictly descriptive fractions and interact the registered histories with the
score decomposition. No more model runs; no change to the verdict."""
import sys
sys.dont_write_bytecode=True
import gzip,hashlib,itertools,json
from pathlib import Path
import torch as t

t.set_num_threads(1)
R=Path(__file__).resolve().parent; assert Path.cwd()==R
out=R/'output.txt'
marker='\nSupplement | '
original=out.read_text().split(marker)[0]
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert 'weights, design and code hashes unchanged PASS' in original
assert 'D126 verdict:' in original
wf=Path.home()/'Projects/daughter-eim1/weights/daughter-eim1/model.safetensors'
w=sha(wf); assert 'after model.safetensors sha256 '+w in original
assert 'after PREREG.md sha256 '+sha(R/'PREREG.md') in original
poems={r['seed']:r['text'] for r in map(json.loads,Path('poems.jsonl').read_text().splitlines())}
seeds=list(poems); assert seeds==list(range(126270001,126270513))
indices=[(s,j) for s,x in poems.items() for j,c in enumerate(x[:-1]) if c=='。']
controls=['+'.join('n'+str(j) for j in g) for g in itertools.combinations((26,30,68,73,95,102,110),3) if 30 in g]
eq=['replace:'+x for x in controls]
target='n8+n106+n121'
want=['intact',target,'n8','n106','n121','hybrid:V','hybrid:P']+controls+eq

def cells(row):
    tilde,lf,space=map(float,row); b=tilde+lf+space
    assert 0<tilde<b<=1 and lf>0 and space>0
    return [b*100,tilde/b*100,tilde*100,lf*100,space*100]

def row_key(row):return (int(row[0]),int(row[1]))

data=[]; hist=[]; nrows=0; ids=[]
with gzip.open('breaks.tsv.gz','rt') as f:
    next(f)
    for (s,p),items in itertools.groupby((ln.rstrip('\n').split('\t') for ln in f),row_key):
        assert (s,p)==indices[len(data)]
        prefix=poems[s][:p+1]; assert prefix[-1]=='。'
        seen=[prefix[i+1] for i,c in enumerate(prefix[:-1]) if c=='。']
        ws=bool(set(seen)&set('\n ')); tilde='~' in seen
        group='first' if not seen else 'both' if ws and tilde else 'white' if ws else 'tilde' if tilde else 'neither'
        bank={}; found=set()
        for r in items:
            nrows+=1
            assert r[2]==group and r[3] not in found
            found.add(r[3]); v=cells(r[4:7]); h=r[3].startswith('hybrid:')
            if h: assert r[7:]==['NA']*3
            if r[3] in want: bank[r[3]]=[v,[float('nan')]*5 if h else cells(r[7:])]
        assert len(found)==68 and len(bank)==len(want)
        data.append([bank[k] for k in want]); hist.append(group); ids.append(s-seeds[0])
assert len(data)==len(indices)
x=t.tensor(data,dtype=t.float64); del data
A,M=x[:,0],x[:,1]; D=A-M; native_delta=A-x[:,7:22].mean(1); repl=x[:,22:].mean(1)
excess_nat=D-native_delta; excess_eq=A-repl
extras=D-(A[:,None]-x[:,2:5]).sum(1)
frac_B=D[:,:,0]*(A[:,:,1]+M[:,:,1])/200
frac_Q=D[:,:,1]*(A[:,:,0]+M[:,:,0])/200
assert (frac_B+frac_Q-D[:,:,2]).abs().max()<1.e-9
on_v=(x[:,5,0]-M[:,0]+A[:,0]-x[:,6,0])*.5
on_p=(x[:,6,0]-M[:,0]+A[:,0]-x[:,5,0])*.5
assert (on_v+on_p-D[:,0]).abs().max()<1.e-9
checks=0
for mode,k in enumerate(('ON','OFF')):
    for name,ys in zip(('joint','excess-native','excess-equal'),(D,excess_nat,excess_eq)):
        for i,label in enumerate(('B','Q','~')):
            key=f'{k} {label} {name} {ys[:,mode,i].mean():+.4f} ['
            assert key in original,key
            checks+=1
    section=original.split(f'{k} | additivity:')[1].split(f'{k} | controls')[0]
    for i,label in enumerate(('B','Q')):
        assert f'A {extras[:,mode,i].mean():+.4f} [' in section
        checks+=1
    line=next(r for r in original.splitlines() if f'{k} {target} Δ~' in r)
    for part,label in ((frac_B,'B'),(frac_Q,'Q')):
        assert f'via {label} {part[:,mode].mean():+.4f} [' in line
        checks+=1

# Resample the same poems, preserving stops, for the additional descriptions.
G=t.Generator().manual_seed(12627501); n=len(seeds)
boot=t.randint(n,(5000,n),generator=G)
ids=t.tensor(ids); rows=[]; add=rows.append
add('post-primary descriptive calculations (no new draws or model evaluations). No new gates.')
add('primary output sha256 '+hashlib.sha256(original.encode()).hexdigest())
add(f'Saved data: {len(indices)} stops and {nrows} rows, identities, history labels and coverage PASS; {checks} reported point estimates reproduced from the probability cells.')

def bootavg(v,mask):
    # Row zero: actual data. Other rows: resampled numerator/denominator pairs.
    totals=t.zeros((n,v.size(-1)),dtype=t.float64).index_add_(0,ids[mask],v[mask])
    weights=t.bincount(ids[mask],minlength=n).double()
    den=weights[boot].sum(1)
    assert den.min()>0
    means=t.cat([totals.split(1,dim=1)[i][boot].sum(1)/den[:,None] for i in range(v.shape[1])],dim=1)
    return t.cat((v[mask].mean(0,keepdim=True),means))

def show(a):
    lo,hi=t.quantile(a[1:],t.tensor([.025,.975],dtype=t.float64))
    return f'{a[0]:+.4f} [{lo:+.4f}, {hi:+.4f}]'

f=bootavg(t.cat((frac_B,frac_Q,D[:,:,2]),1),t.ones(len(indices),dtype=t.bool))
for j,label in enumerate(('ON','OFF')):
    a=f[:,j]/f[:,j+4]*100; b=f[:,j+2]/f[:,j+4]*100
    add(f'{label} % of mean Δ~ by midpoint allocation, ratio of means: break {show(a)}%, choice {show(b)}%')
add('Exploratory cross: prior-follower strata × symmetric ON substitution split; outer bounds are pointwise paired 95% poem-bootstrap, not simultaneous. All ΔQ in pp.')
values=t.stack((D[:,0,1],D[:,1,1],on_v[:,1],on_p[:,1],excess_eq[:,0,1],excess_eq[:,1,1]),1)
for group in ('first','tilde','white','both','neither'):
    pick=t.tensor([u==group for u in hist]); a=bootavg(values,pick)
    add(f'{group} {int(pick.sum())} stops from {len(ids[pick].unique())} poems, Q ON {show(a[:,0])} OFF {show(a[:,1])}, ON via vocabulary {show(a[:,2])} via pointer {show(a[:,3])}; equal excess ON {show(a[:,4])} OFF {show(a[:,5])}')
add('supplement.py sha256 '+sha(R/'supplement.py'))
assert sha(wf)==w
add('weights after supplement sha256 '+w)
add(original.splitlines()[-1])
contents=original+marker+'\n'.join(rows)+'\n'
if marker not in out.read_text():
    with out.open('a') as f: f.write(contents[len(original):])
assert contents==out.read_text()
print('\n'.join(rows))
