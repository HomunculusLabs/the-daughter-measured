"""Secondary D51 E5 word swap, actual stock forward, no hand-coded network and no sampler temperature."""
import sys
sys.dont_write_bytecode=True
import math,random,time
from collections import defaultdict
from statistics import NormalDist
import torch
from prepare import FAMILY,TRIO,gate

def swaps(m,slots,common):
    start=time.monotonic(); rng=random.Random(81085)
    cues=[m.id[c] for c in FAMILY]; L=len(cues)
    pool=[m.id[c] for c in m.vocab if c not in FAMILY and common[c]>=100]
    gate(len(pool)>=8 and len(cues)==12 and set(FAMILY[:3])==set(TRIO),f'{len(slots)} raw slots, {L} row 108 cues, 8 outsiders per slot from {len(pool)} characters ending >=100 lines in first 10000')
    slots=sorted(slots); P=len(slots); length=defaultdict(list)
    for s,(_,i,text) in enumerate(slots):
        assert text[0]=='~' and text[i] in m.id and i<len(text)
        length[len(text)].append(s)
    # For each context compare the same output alternatives, omitting only the character installed in the cue position.
    replacement=torch.tensor([cues+rng.sample(pool,8) for _ in slots],dtype=torch.long)
    Q=torch.zeros(P,L+8,L,dtype=torch.float64)
    done=0; next_print=600
    for t,indices in sorted(length.items()):
        batch=max(2,320//t)
        for k in range(0,len(indices),batch):
            ii=indices[k:k+batch]
            toks=torch.tensor([m.encode(slots[j][2]) for j in ii],dtype=torch.long)[:,None,:].repeat(1,L+8,1)
            for row,j in enumerate(ii): toks[row,:,slots[j][1]]=replacement[j]
            ids=toks.flatten(0,1)
            lp=m.forward(ids)[:,-1,:]
            if not done:
                one=m.forward(ids[:1])[0,-1]
                gate(float((one.exp()-lp[0].exp()).abs().max())<1.e-12,'batched stock probabilities agree with single prefix')
            Q[ii]=lp[:,cues].exp().reshape(len(ii),L+8,L)
            done+=len(ii)
        if done>=next_print:
            print(f'  swap progress {done}/{P} slots, {time.monotonic()-start:.1f}s',flush=True); next_print+=600
    gate(bool((Q>0).all()) and done==P,'positive raw model probabilities for every slot, cue and target')
    # Cluster by poem to handle multiple reservoir selections falling in one poem.
    poems,cluster=torch.unique(torch.tensor([s[0] for s in slots]),return_inverse=True)
    print(f'{P} slots in {len(poems)} independent poems. Stock pre-temperature P, cue in same prefix vs average over 8 outsiders. 95% paired log delta intervals clustered by poem.')
    inside=Q[:,:L]; base=Q[:,L:].mean(dim=1,keepdim=True).expand_as(inside)
    same=torch.eye(L,dtype=torch.bool); top=torch.arange(L)<3
    both=top[:,None]&top[None,:]; other=~(top[:,None]|top[None,:])
    for label,test in [('row 108 except identity',~same),('within 音君心',~same&both),('outside internal pairs',~same&~both),('neither 音君心',~same&other),('self positive control',same)]:
        a,b=(torch.zeros(len(poems),dtype=torch.float64).scatter_add_(0,cluster,U[:,test].sum(1)) for U in (inside,base))
        a0,b0=a.sum(),b.sum(); effect=float(a0/b0)
        diff=a/a0-b/b0
        se=math.sqrt(float(diff.square().sum())*len(a)/(len(a)-1)); z=NormalDist().inv_cdf(.975)
        lo,hi=effect*math.exp(-z*se),effect*math.exp(z*se)
        print(f'SWAP {label}: ratio {effect:.4f} [{lo:.4f}, {hi:.4f}] numerator={float(a0):.6f} control={float(b0):.6f} SElog={se:.6f}')
    print('Arbitrary word substitution, not a sound-only intervention. End position and intervening text fixed. Poem-level uncertainty does not generalize to new vocabulary.')
