"""D134 mechanical checks on recorded statistics, no model calls.
Run with dpy receipts.py after dpy analyze.py. Append a labeled display note
and a shorter rendering for the brief, leaving every original log line in place.
Subsequent calls also check numeric literals in the deliverables when present.
"""
from pathlib import Path
import sys, os, io, csv, gzip, hashlib, math, re
sys.dont_write_bytecode=True
assert Path.cwd()==Path(__file__).resolve().parent
os.environ['TMPDIR']=os.environ['XDG_CACHE_HOME']=str(Path.cwd())
import torch as t
t.set_num_threads(1)
path=Path('output.txt')
text=path.read_text(encoding='utf8')
marker='POST-RUN receipt arithmetic (dpy receipts.py; no model rerun)'
base=text.split(marker)[0]
assert 'D134 complete; integrity gates passed' in base and 'GATE FAIL' not in base
for p in ['PREREG.md','analyze.py','poem.txt','poem_stats.tsv.gz']:
    assert hashlib.sha256(Path(p).read_bytes()).hexdigest() in base
r={}
with gzip.open('poem_stats.tsv.gz','rt',encoding='utf8') as f:
    for row in csv.DictReader(f,delimiter='\t'):
        a=row['arm']; rows=r.setdefault(a,[])
        assert int(row['seed'])==134270000+len(rows)
        assert bool(row['seq_kl'])==bool(row['mean_tv'])==(len(rows)<1024)
        rows.append([float(row[k] or 'nan') for k in ('mean_tv','seq_kl','distinct_count','愛你','marks','closed','eligible','same_prefix')])
assert len(r)==12 and all(len(rows)==2048 for rows in r.values())
names=list(r); assert names[:2]==['stock','T8m']
x=t.tensor(list(r.values()),dtype=t.float64).transpose(0,1).contiguous()

def distribution(y,seed):
    # Paired index gather (not count-matrix multiplication), ratio of sums.
    rng=t.Generator().manual_seed(seed); n=len(y); out=[]
    for _ in range(20):
        idx=t.randint(n,(100,n),generator=rng)
        out.append(y[idx].sum(1))
    return t.cat(out)

def habits(s):
    z=t.stack((s[...,0]/(79*2048),s[...,1]/2048,s[...,2]/2048,s[...,3]/s[...,4]),-1)
    return z-z[...,:1,:]

def limits(v):
    z=v.sort(dim=0).values
    result=[]
    for q in (.025,.975):
        n=q*(len(z)-1); k=int(n)
        result.append(z[k]*(k+1-n)+z[k+1]*(n-k))
    return result

la=x[:1024,:,:2]; fb=x[:,:,2:7]
values=t.cat((la.sum(0)/1024,habits(fb.sum(0))),-1)
samples=t.cat((distribution(la,1342701)/1024,habits(distribution(fb,1342702))),-1)
lo,hi=limits(samples)
summary=io.StringIO()
print(marker,file=summary)
print('Display correction: SUMMARY stock KL_reduction_vs_T8m=+0.0000% was a placeholder for the reference, not a measured reduction. Stock is the comparison target (KL to itself 0); the literal reduction relative to T8m is 100%. No variant or decision affected.',file=summary)
print('Short display: bytes, TV percent, whole-poem KL [95%], gates; full precision for reporting above.',file=summary)
for i,a in enumerate(names):
    def line(prefix): return next(s for s in base.splitlines() if s.startswith(prefix+' '+a+' '))
    checks=[]
    for j,met in enumerate(['TV','KL','distinct','愛你','marks','closure']):
        record=next(s for s in base.splitlines() if s.startswith('TEST '+a+' '+met+' '))
        v,l,h,m=map(float,re.findall(r'[-+]?\d+\.\d+',record))
        assert max(abs(v-values[i,j].item()),abs(l-lo[i,j].item()),abs(h-hi[i,j].item()))<5.00001e-9,(a,met,record)
        left=-math.inf if j<2 else -m
        decision='PASS' if l>=left and h<=m else 'FAIL' if l>m or h<left else 'UNRESOLVED'
        assert record.endswith(decision)
        checks.append(decision)
    s=line('SUMMARY'); n=checks.count('PASS'); eq=int((x[:,i,-1]==80).sum())
    assert f'pass={n}/6' in s and f'replay={eq}/2048' in s
    if i:
        saved=100*(1-values[i,1].item()/values[1,1].item())
        assert f'KL_reduction_vs_T8m={saved:+.4f}%' in s
        codes,scales,pay=map(int,re.search(r'codes=(\d+) scales=(\d+) scale_bytes=\d+ payload=(\d+)',line('PACK')).groups())
        assert pay==codes+4*scales and f'payload={pay}' in s
    else: pay='reference'
    print(f'SHORT {a} {pay} {100*values[i,0]:.5f}% {values[i,1]:.5f} [{lo[i,1]:.5f}, {hi[i,1]:.5f}] {n}/6',file=summary)
for s in base.splitlines():
    if not s.startswith('PAIRED KL '): continue
    if 'interaction' in s: terms=[('D32',1),('Tag32',-1),('Sound32',-1),('T8m',1)]
    else: terms=[(s.split()[2],1),(s.split()[4],-1)]
    v=sum(k*values[names.index(a),1] for a,k in terms)
    draws=sum(k*samples[:,names.index(a),1] for a,k in terms)
    l,h=limits(draws)
    assert s.endswith(f'{v:+.8f} [{l:+.8f}, {h:+.8f}]'),s
print('CHECK all per-arm estimates, paired interval endpoints and KL contrasts reproduce from poem_stats.tsv.gz; decoded payload arithmetic checked.',file=summary)
tail=summary.getvalue()
if marker in text: assert text==base+tail
else:
    with path.open('a',encoding='utf8') as f: f.write(tail)
print(tail,end='')
for fname in ('brief.md','index_line.txt','followups.json'):
    if Path(fname).exists():
        doc=Path(fname).read_text(encoding='utf8')
        if fname=='index_line.txt': assert len(doc.splitlines())==1
        if fname=='brief.md':
            assert doc.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# ')
            assert re.findall(r'^## (.*)$',doc,re.M)==['Verified','What it means','Open questions']
        tokens=set(re.findall(r'[+-]?\d+(?:\.\d+)?(?:/\d+)?%?',doc))
        missing=[v for v in sorted(tokens) if v not in base+tail]
        print(fname,'distinct_numeric_literals',len(tokens),'missing',missing)
        assert not missing
