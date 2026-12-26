"""D53-audit-v: stock probes and intervention, not a call into the source D53 workers."""
import sys
sys.dont_write_bytecode=True
from recount import *
# During first dispatch a literal % in the zero-cell printout failed; re-read the corrected source and finish in the same slot when possible.
if Path('recount.log').exists() and 'RECOUNT COMPLETE' not in Path('recount.log').read_text():
    import runpy,traceback
    try:runpy.run_path('recount.py')['main']()
    except Exception:traceback.print_exc()
sys.stdout=open('stockcheck.log','w',buffering=1)
print('stockcheck: stock',sha(weight),'threads',t.get_num_threads(),'nice',os.nice(0))
poems,x,free,raw,h,cases,at=data();n=len(poems); q=readpt('twins.pt');rawtw=fromgz(D/'twins.jsonl.gz')
def genlog(q):
    q[...,1]=-t.inf
    return (q/.85).softmax(-1)
assert m.generate('~',80,.85,seed)+'\n'==(D/'poem.txt').read_text()==(D.parent/'20261225-wave7-D52/poem.txt').read_text()
print('ritual agrees',seed)
sp=(n//20+1)*t.arange(20); probe=t.cat((sp,cases))
for k in probe.tolist():assert m.generate('~',80,.85,first+k)==poems[k]
print('stock.generate actual',len(cases),'spread',len(sp),'agree')
# True stock multinomial applied step-by-step to stock teacher-forced distributions for a deterministic sample of the arms
samp=t.arange(0,len(rawtw),101);maxerr=0.
for a,lab in enumerate(['CAT','OWN','RARE']):
    arm=q['ARM'][lab][samp];P=genlog(m.forward(t.nn.functional.pad(arm[:,:-1],(1,0))))
    for kk,row in enumerate(samp.tolist()):
        s,src,ex=rawtw[row][:3];g=rng(s); yy=P[kk]; maxerr=max(maxerr,float((yy[ex]-q['NEXT'][lab][row]).abs().max()))
        yy[ex-1,cat]=0
        actual=t.tensor([t.multinomial(p,1,generator=g).item() for p in yy]);lo=ex-int(lab=='OWN')
        assert t.equal(actual[lo:],arm[kk,lo:])
print('twin suffix replay stock torch.multinomial rows per arm',len(samp),'max NEXT abs diff',maxerr);assert maxerr<1e-5
# reproduce the exact set of indexes, compare teacher-forced probabilities and deterministic choices against the original corpus
spread=t.linspace(0,n-1,4096,dtype=t.long);probe=t.cat((cases,spread)).unique();largest=0.;gap=0.
for piece in probe.split(32):
    Q=genlog(m.forward(x[piece,:-1]));diff=(Q[:,:,cat]-raw[piece]).abs();largest=max(largest,float((diff/raw[piece]).max()));gap=max(gap,float(diff.max()))
    g=t.stack([t.empty((C,V),dtype=d).exponential_(generator=rng(first+i)) for i in piece.tolist()]);assert t.equal((Q/g).argmax(-1),x[piece,1:])
print('teacher-forced samples',len(probe),'all positions agree; max relative %.1e abs %.2g'%(largest,gap));stamp('saved p verified')
# D52 check: when no prior cat, vocab (pure) cat mass is p_cat/(1-copy).
with gzip.open('../20261225-wave7-D52/corpus.txt.gz','rt') as file:prev=encoded([z.rstrip('\n').replace('⏎','\n')[:80] for z in file])
cond=prev==lastchar;at_risk=(prev==cat).cumsum(1)==0
V0=[]
for part in prev.split(40):
    store={};post=m.forward(part,store);V0.append((post[:,:,cat]-t.log1p(-store['copy'].sum(-1))).exp())
V0=t.cat(V0);print('D52 T=1, unmixed',int((cond&at_risk).sum()),f'{V0[cond&at_risk].mean()/V0[(~cond)&at_risk].mean():.2f}')
# input-only ablations in memory and random whole-tag control words on ALL paired pages
src,k,_=q['key']; z=x[src]; rows=t.arange(len(z)); ownword=wd[q['ARM']['OWN'][rows,k]]; narrow=m.encode('裏裡上下中間邊'); gen=rng(seed+20)
original_embedding=m.embed; original_output=m.unembed.clone()
for method,j in [('remove',89),('remove',88),('substitute',89),('substitute',88)]:
    m.embed=original_embedding.clone();ctx=z.clone()
    if method=='remove':
        vector=m.W['descriptors'][:,cat].clone();vector[j]=0;m.embed[cat]=m.W['input.meaning'].mv(vector)+m.W['input.word'][:,cat];new=cat
    else:
        pool=indices(desc[j]&(t.arange(V)!=cat));new=pool[t.randint(len(pool),(len(z),),generator=gen)]
    ctx[rows,k+1]=new;P=t.zeros((len(z),V),dtype=d)
    for last in k.unique().tolist():
        for ids in indices(k==last).split(72):P[ids]=genlog(m.forward(ctx[ids,:last+2])[:,-1])
    mass=P[:,wh].sum(1)
    print(method,j,f'row 76 over {len(z)} {mass.mean():.1%} ({mass.mean():.6%}) OWN-word-restricted {mass[ownword].mean():.1%} narrow {P[:,narrow].sum(1).mean():.1%}')
    assert t.equal(original_output,m.unembed);m.embed=original_embedding;stamp(method+str(j))
print('STOCK COMPLETE',sha(weight));assert sha(weight)==expected
