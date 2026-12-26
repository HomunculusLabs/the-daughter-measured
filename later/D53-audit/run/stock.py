"""Stock and independent functional replay. No D53 code invoked. Run via dpy from here."""
import sys
sys.dont_write_bytecode=True
from base import *
from daughter import rms_norm
sys.stdout=open('stock.log','w',buffering=1)
print('STOCK',digest(WEIGHT),'threads',T.get_num_threads(),'nice',os.nice(0),'torch',T.__version__)
ps,x,free,raw,h=sample(); n=len(x); t=T.arange(80); fi=free.nonzero().flatten(); cats=(~free).nonzero().flatten()
step=h.sum(0); freq=T.bincount(x[free,1:].flatten(),minlength=L)
print('sets:',[(k,cs) for k,cs in zip(names,chars)])
counts=(W['bias'][0].exp()*57714/L).round().long()-1
print('D17 bias 57714/384 exp(b)-1 rounded: total',counts.sum().item(),'貓',counts[cat].item(),'tags',rows[:,cat].nonzero().view(-1).tolist())
print('row 76',m.decode(where.nonzero().view(-1).tolist()))
print('ritual stock == original == D52',m.generate('~',80,.85,SEED)+'\n'==(D/'poem.txt').read_text()==(S/'poem.txt').read_text(),'seed',SEED)
probe=T.arange(20)*(n//20+1)
def stock(ids):return sum(m.generate('~',80,.85,start+i)==ps[i] for i in ids.tolist())
print('G2 stock.generate matched',stock(probe),'of',len(probe),'spread,',stock(cats),'of',len(cats),'actual cats')

def pr(z):
    z[...,1]=-T.inf
    return (z/.85).softmax(-1)

def noise(seeds):
    # Verify seeded samples at ALL time steps in one shot on teacher-forced pages.
    return T.stack([T.empty(80,L,dtype=dbl).exponential_(generator=rng(s)) for s in seeds])

def audit_sample(js):
    err=0; same=0; errs=0
    for j in js.split(48):
        p=pr(m.forward(x[j,:-1])); gap=(p[:,:,cat]-raw[j]).abs(); err=max(err,float((gap/raw[j]).max())); errs=max(errs,float(gap.max()))
        tokens=(p/noise((j+start).tolist())).argmax(-1);same+=int((tokens==x[j,1:]).all(1).sum())
    print(f'G3 stock.forward pre-mask-id1 then temp 0.85; max relative {err:.1e}, max absolute {errs:.3g}, poems exact seeded choices {same}/{len(js)} all 80 steps')
    assert err<1e-3 and same==len(js)
audit_sample(probe); audit_sample(T.cat([T.linspace(0,n-1,4096,dtype=T.long),cats]).unique())
stamp('corpus checks')
# Cross-card context. Remove pointer via its recorded mass, do not remove ＊ (D52 vocabulary probabilities).
with gzip.open(S/'corpus.txt.gz','rt') as f: prev=encode([r.rstrip('\n').replace('⏎','\n') for r in f])[:,:80]
valid=(prev==cat).cumsum(1)==0; de=prev==I['的']; r=[]
for pages in prev.split(50):
    c={}; lp=m.forward(pages,c); r.append(lp[:,:,cat].exp()/(1-c['copy'].sum(-1)))
voc=T.cat(r); print('D52 O95 input only prior to pointer T=1 unmasked, steps',int((valid&de).sum()),f'的 vocabulary lift {float(voc[valid&de].mean()/voc[valid&~de].mean()):.2f}')
# Replay PPS picks from saved hazards; census reconstructed independently from W, not from D15.
triples=data(D/'twins.jsonl.gz'); J=T.arange(len(triples)); z=T.tensor([r[:3] for r in triples]); j=z[:,1]-start; k=z[:,2]-1
arm={a:encode([r[3+b] for r in triples]) for b,a in enumerate(['CAT','OWN','RARE'])}
assert T.equal(z[:,0],53900001+J)
dist=h[:,:79].reshape(-1).cumsum(0); r=T.rand((),generator=rng(),dtype=dbl)
picks=T.searchsorted(dist/dist[-1],(J+r)/len(J)); assert T.equal(picks,j*79+k) and len(j.unique())==len(J)
rare=sorted(others,key=lambda a:(int(counts[a]),a))[:40]; f=T.tensor(rare)[T.randint(len(rare),(len(J),),generator=rng(SEED+5))]
assert (arm['CAT'][J,k]==cat).all() and (arm['OWN'][J,k]!=cat).all() and T.equal(arm['RARE'][J,k],f)
saved=T.load(D/'twins.pt',map_location='cpu',weights_only=True)
print('PPS and RARE replay OK',len(triples),'unique sources',len(j.unique()),'rare',m.decode(rare),'range',int(counts[rare[0]]),int(counts[rare[-1]]))
print('OWN and RARE same forced token on',int((arm['OWN'][J,k]==f).sum()),'rows; identical final texts',int((arm['OWN']==arm['RARE']).all(1).sum()))
assert T.equal(saved['key'],T.stack([j,k,f]))
for a,aa in arm.items():
    assert T.equal(aa,saved['ARM'][a]) and ((aa==x[j,1:])|(t>=k[:,None])).all() and not ((aa==cat)&(t<k[:,None])).any()
print('shared prefixes verified; OWN later 貓',int((arm['OWN']==cat).any(1).sum()),'RARE later 貓',int((arm['RARE']==cat).any(1).sum()))
# Test suffixes and OWN token via stock all 24000 rows. Save exact NEXT probability distributions in memory.
nextp={}
for a,aa in arm.items():
    ok=0; v=[]
    for ix in J.split(48):
        y=T.cat([T.zeros(len(ix),1,dtype=T.long),aa[ix,:-1]],1)
        p=pr(m.forward(y)); bb=T.arange(len(ix)); v.append(p[bb,k[ix]+1]); p[bb,k[ix],cat]=0
        b=(p/noise(z[ix,0].tolist())).argmax(-1)
        ok+=int(((b==aa[ix])|(t < (k[ix,None]+(a!='OWN')))).all(1).sum())
    nextp[a]=T.cat(v); delta=(nextp[a]-saved['NEXT'][a]).abs().max().item()
    stamp(f'{a} suffix replay {ok}/{len(J)} NEXT max abs error {delta:.2g}')
    assert ok==len(J) and delta<1e-5
# direct subtraction of input-only contribution, never edit file or W
old=m.embed; g=rng(SEED+20)
def direct(tokens):
    out=T.empty(len(J),L,dtype=dbl)
    for length in k.unique():
        which=J[k==length]
        for ix in which.split(72):
            inputs=T.cat([x[j[ix],:int(length)+1],tokens[ix,None]],1)
            out[ix]=pr(m.forward(inputs)[:,-1])
    return out
for rr,nam in [(89,'HOUSE'),(88,'LIVING')]:
    pool=[i for i in range(L) if rows[rr,i] and i!=cat]
    print(nam,'pool',m.decode(pool));nextp[nam]=direct(T.tensor(pool)[T.randint(len(pool),(len(J),),generator=g)])
for idx in [[89],[88],[88,89]]:
    m.embed=old.clone();m.embed[cat]-=W['input.meaning'][:,idx]@W['descriptors'][idx,cat]
    nextp['minus'+','.join(map(str,idx))]=direct(T.full_like(J,cat));m.embed=old
own_w=word[arm['OWN'][J,k]]; narrow=[I[c] for c in '裏裡上下中間邊']
print('X2 stock row 76 at next step, two denominators. OWN was a word on',int(own_w.sum()),'of',len(J))
for a,p in nextp.items():
    v=p[:,where].sum(1); q=p[:,narrow].sum(1)
    print(f'{a} all {v.mean():.1%} ({v.mean():.6%}); matched OWN-word only {v[own_w].mean():.1%}; narrower 裏裡上下中間邊 all {q.mean():.1%}')
stamp('X2 complete')
# The initial all-stock L1 tail was stopped for load; use swaps.py instead on replay.
if '--slow-grid' not in sys.argv:
    print('STOCK COMPLETE',digest(WEIGHT));assert stocksha==digest(WEIGHT)
    sys.exit(0)
# L1: reconstruct exact 400 context draws and the full swap grid. Run stock in batches on variable-length prefixes.
near=neighbour(freq); g=rng(SEED+1); A=[]
while len(A)<400:
    end=T.multinomial(step,1,generator=g).item(); who=fi[T.randint(len(fi),(1,),generator=g)].item()
    if end<3 or not word[x[who,end]]:continue
    possible=[s for s in range(max(1,end-9),end) if word[x[who,s]]]
    if possible:A.append((who,end,possible[T.randint(len(possible),(1,),generator=g).item()]))
print('L1 first draw (row, length, earlier index in prompted text)',A[0], 'words',len(words),'distinct source poems',len(set(a for a,_,_ in A)))
print('L1 frequency range of 的 comparators:',int(freq[I['的']]),'versus',freq[near[I['的']]].tolist())
for tag in ['earlier','last']:
    y=T.zeros(len(A),L,dtype=dbl)
    for i,(who,end,earlier) in enumerate(A):
        for subset in words.split(96):
            args=x[who,:end+1].repeat(len(subset),1);args[:,earlier if tag=='earlier' else -1]=subset
            y[i,subset]=pr(m.forward(args)[:,-1])[:,cat].log()
        if (i+1)%100==0:stamp(f'L1 {tag} {i+1}')
    ids=groups[0]; w=freq[ids].double()/freq[ids].sum(); nbr=T.tensor([near[c] for c in ids]); score=(y[:,ids]-y[:,nbr].mean(-1))@w
    boot=score[T.randint(len(A),(1000,len(A)),generator=rng())].mean(1).exp().sort().values
    pct=(y.mean(0)[shadows(ids,near,100)]@w < y.mean(0)[ids]@w).double().mean()
    print(f'L1 {tag} aging {score.mean().exp():.2f} [{boot[25]:.2f}, {boot[975]:.2f}] larger than {pct:.1%}')
    fac={a:float((y[:,a].mean()-y[:,near[a]].mean()).exp()) for a in near}
    for label,keep in [('reported',lambda a:freq[a]>=500*n/300000),('all positive',lambda a:freq[a]>0)]:
        rank=sorted((a for a in fac if keep(a)),key=lambda a:-fac[a]);print(tag,label,len(rank),'; '.join(f'{V[a]} {fac[a]:.2f}' for a in rank[:8]+rank[-2:]))
    print('aging',', '.join(f'{V[c]} {fac[c]:.2f}' for c in ids))
print('STOCK COMPLETE',digest(WEIGHT));assert stocksha==digest(WEIGHT)
