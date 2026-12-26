"""Independent receipt checks: rerun with dpy verify.py after confirm (and optionally free)."""
import sys,csv,gzip,math,copy,hashlib
from pathlib import Path
sys.dont_write_bytecode=True
from core import init,hashgate,sha,N,T,V,SEEDS,th,show

def loadwords(path,m):
    seqs=Path(path).read_text().splitlines()
    return th.tensor([[m.id[{'⏎':'\n','␠':' '}.get(c,c)] for c in s] for s in seqs])

def readtab(name):
    with open(name) as f: return list(csv.DictReader(f,delimiter='\t'))

def verify():
    m=init(); log=Path('output.txt').read_text(); held=loadwords('confirm-stock.txt',m); disc=loadwords('discovery-stock.txt',m)
    assert len(disc)==384 and len(held)==1536 and held.size(1)==T+1 and (held[:,0]==0).all() and not (held==1).any()
    n=len(held); rows=readtab('poems.tsv'); pairs=readtab('pairs.tsv'); words=readtab('vocab.tsv'); assert len(rows)==n and len(pairs)==n//2 and len(words)==V
    assert sum(int(r['n']) for r in words)==n*T and all(int(r['n'])==c for r,c in zip(words,th.bincount(held[:,:-1].flatten(),minlength=V).tolist()))
    assert len(set(map(tuple,disc.tolist())) & set(map(tuple,held.tolist())))==0
    for file in ['discovery-stock.txt','confirm-stock.txt','poems.tsv','pairs.tsv','vocab.tsv','poem.txt']:
        assert sha(file) in log,file
    def close(x,y,tol): assert abs(x-y)<tol,(x,y,tol)
    for key,table in [('TV',rows),('KL',rows),('stock.lag1',rows),('pos.lag1',rows),('stock.oldmass',rows),('full.off',pairs),('semantic.off',pairs),('full.swap',pairs),('advantage.swap',pairs)]:
        avg=math.fsum(float(r[key]) for r in table)/len(table); value='%+.7f'%avg
        assert any(line.startswith(key+' ') and value in line for line in log.splitlines()),(key,value)
        print('verified mean',key,value)
    # Check all pair-table row and column indices and bilinear additivity; spot check full scores via explicit Q,K,V,O path.
    W=m.W; sample={0,2,3,4,5,6,18,197,259,383}; maxerr=0; nf=0
    h=m.embed/(m.embed.square().mean(-1,True)+1e-6).sqrt(); q=W[N+'.q']@h.T; k=W[N+'.k']@h.T; val=W[N+'.o']@(W[N+'.v']@h.T)
    with gzip.open('all-pairs.tsv.gz','rt') as f:
        reader=csv.reader(f,delimiter='\t'); header=next(reader); assert len(header)==19
        for row in reader:
            i,j=divmod(nf,V); assert row[:4]==[str(i),str(j),show(m.vocab[i]),show(m.vocab[j])]
            scalars=list(map(float,row[4:])); assert all(math.isfinite(v) for v in scalars)
            for z in (0,5,10): maxerr=max(maxerr,abs(scalars[z]-sum(scalars[z+1:z+5])))
            if i in sample and j in sample:
                for want,x in zip(scalars[::5],[(q[:64,i]@k[:64,j])/math.sqrt(128),(q[64:,i]@k[64:,j])/math.sqrt(128),val[:,i]@m.unembed[j]]): maxerr=max(maxerr,abs(want-float(x)))
            nf+=1
    assert nf==V**2 and maxerr<1e-6; print('pair table: indices, sums and spot checks OK',nf,'max absolute error %.3g'%maxerr)
    # Independent removal: kill V rather than O; use stock forward directly rather than run().
    kill=copy.copy(m); kill.W=m.W.copy(); kill.W[N+'.v']=th.zeros_like(W[N+'.v']); max_tv=max_echo=max_age=0.
    tags=[set(th.where(row>0)[0].tolist()) for row in W['descriptors'][:96].T]; bad=set(m.encode('~＊。\n，？！ ')); vocab=set(range(V))-bad
    for a in [0,128,768,n-2]:
        seq=held[a:a+2,:-1]; cache={}; orig=m.forward(seq,cache).exp(); cut=kill.forward(seq).exp(); score=[]
        for i in range(2):
            max_tv=max(max_tv,abs(float((orig[i]-cut[i]).abs().sum()/2/T)-float(rows[a+i]['TV'])))
            max_age=max(max_age,abs(float(cache[N][i].diagonal(-1)[3:].mean())-float(rows[a+i]['stock.lag1'])))
            for t in range(12,T):
                x,y=seq[i].tolist(),seq[1-i].tolist(); choices=vocab-set(x[:t+1])-set(y[:t+1]); choices=sorted(choices)
                def palette(s): return set().union(*(tags[c] for c in s[:t-3] if c not in bad))
                a1,a2=palette(x),palette(y); sign=th.tensor([int(bool(tags[c]&a1))-int(bool(tags[c]&a2)) for c in choices],dtype=th.float64)
                def contrast(probs):
                    r=probs[i,t,choices]; return float(r@sign/r.sum())
                score.append(contrast(orig)-contrast(cut))
        max_echo=max(max_echo,abs(math.fsum(score)/len(score)-float(pairs[a//2]['full.off'])))
    assert max(max_tv,max_echo,max_age)<1e-10
    print('stock V-zero vs cluster ledger; direct TV,lag1,Python-set echo maximum deviations',max_tv,max_age,max_echo)
    if Path('paired-free.tsv').exists():
        k=loadwords('confirm-off.txt',m); assert k.size()==held.size() and sha('confirm-off.txt') in log
        sample=SEEDS['confirm'][0]+len(held)-1
        for model,corpus in [(kill,k),(m,held)]: assert model.generate('~',80,temperature=.85,seed=sample)==m.decode(corpus[-1].tolist())
        print('last paired stock + ablated seed independently verified via generate()',sample)
    hashgate('end'); print('VERIFY PASS')
if __name__=='__main__':
    class Report:
        def __init__(self): self.f=open('verify.txt','w',buffering=1)
        def write(self,s): self.f.write(s); return sys.__stdout__.write(s)
        def flush(self): self.f.flush(); sys.__stdout__.flush()
    sys.stdout=Report(); verify()
