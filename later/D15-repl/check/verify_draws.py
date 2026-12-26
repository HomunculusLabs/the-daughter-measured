"""Check every recorded draw against the actual generator RNG given the observed history.
If all draws agree, induction from bare ~ establishes the full path. In addition run free stock generate on spot seeds.
"""
import sys
sys.dont_write_bytecode=True
from auditlib import *
sys.stdout=open('seeds.txt','w',buffering=1)
m=begin()
import torch as t
q=0
for file,first,number,samples in [('corpus.txt',1,400,[57,311]),('corpus-fresh.txt',401,1600,[122,695,1087]),('new',151225001,9600,[6,902,1743,3300,4819,6267,8637,9409])]:
    texts=read_corpus(file)
    print('stock bare ~ + 80 temperature 0.85 with id 1 barred. seeds',first,'through',first+number-1)
    assert len(texts)==number
    counts=Counter(texts)
    dup=[(first+k,s) for k,s in enumerate(texts) if counts[s]>1]
    print('distinct texts',len(counts),'repeated text seed count',len(dup),'extra copies',len(texts)-len(counts))
    for s,num in counts.most_common(5):
        if num<=1: break
        print('repeated text',num,'seeds', [i for i,x in dup if x==s],repr(s))
    extras=[i-first for i,s in dup][:12]
    samples=samples+extras
    for k in samples: assert texts[k]==m.generate('~',n=80,temperature=.85,seed=first+k)
    print('open-loop generate() exact',len(samples),'seeds',[first+k for k in samples])
    diffs=[]
    for j in range(0,len(texts),32):
        if j%1600==0: print('validation through',j,'of',len(texts),datetime.datetime.now().astimezone().isoformat())
        ids=t.tensor([m.encode(s) for s in texts[j:j+32]])
        assert (ids!=1).all()
        raw=m.forward(ids[:,:-1]); raw[:,:,1]=-t.inf
        probs=(raw/.85).softmax(-1)
        for r,draws in enumerate(probs.unbind(0)):
            seed=first+j+r; g=rng(seed)
            sampled=t.cat([t.multinomial(p,num_samples=1,generator=g) for p in draws.unbind(0)])
            bad=(sampled!=ids[r,1:]).nonzero().view(-1)
            if len(bad): diffs.append((seed,bad.tolist(),texts[j+r]==m.generate('~',80,temperature=.85,seed=seed)))
            q+=len(sampled)
    print(file,'conditional stock replay',len(texts)*80,'draws. poems with any mismatch',len(diffs),diffs[:8]); assert all(v[2] for v in diffs)
print('conditional stock draws checked',q)
assert m.generate('~',80,temperature=.85,seed=20261225)==(rep/'poem.txt').read_text()
print('ritual poem seed 20261225 identical')
gate('post')
