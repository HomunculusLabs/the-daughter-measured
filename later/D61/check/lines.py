"""C3: own teacher-forced readers and BPE on the archived samples, and selection audit."""
import sys
sys.dont_write_bytecode=True
from data61 import *
import torch.nn.functional as F
import math,functools
from collections import defaultdict
print('C3 independent replay, raw weights and archived generated ids only, stock',hashf(paths['D']))
ini={'S':[2,2],'P':[0,3]}
# Re-derive merges over integer token IDs. Merge ids can be looked up directly from the tokenizer.
ids=PT['vocab']; bypair={(ids[a],ids[b]):(k,ids[a+b]) for k,(a,b) in enumerate(PT['merges'])}
sv={s:i for i,s in enumerate(SV)}
@functools.cache
def apply_bpe(text):
    seq=[b+5 for b in text.encode()]
    while True:
        poss=[(bypair[(a,b)],i) for i,(a,b) in enumerate(zip(seq,seq[1:])) if (a,b) in bypair]
        if not poss:break
        (rank,k),_=min(poss)
        # Merge all occurrences of the best pair, non-overlapping from the left.
        toskip=-1
        for (_,tok),i in poss:
            if tok==k and i!=toskip:
                seq[i]=k;seq[i+1]=-1;toskip=i+1
        seq=[x for x in seq if x!=-1]
    assert b''.join(PV[k] for k in seq)==text.encode()
    return tuple(seq)
pattern=re.compile(r"'(?:s|t|re|ve|m|ll|d)| ?[a-zA-Z]+| ?[0-9]+| ?[^a-zA-Z0-9\s]+|\s+(?!\S)|\s+")
def encode(m,s):
    s=s.strip().replace('’',"'")
    if m=='S':
        tokens=re.findall(r"[a-z]+(?:'[a-z]+)*",s.lower())
        return [sv[w] for w in tokens] if all(w in sv for w in tokens) else []
    s=re.sub(r'[^a-zA-Z]+$','',re.sub(r'\bi\b','I',s));s=s[:1].upper()+s[1:]
    seq=[v for word in pattern.findall(s) for v in apply_bpe(word)]
    assert b''.join(PV[x] for x in seq)==s.encode()
    return seq

def logits(m,idx,dtype=T.double):
    w={k:v.to(dtype) for k,v in weights[m].items()}; table=emb[m].to(dtype)
    x=table[idx]; B,L,H=x.shape
    def normal(y,key):return F.rms_norm(y,(H,),w[key],1e-5 if m=='S' else 1e-6)
    def attention(q,k,v):
        def split(v):return v.reshape(B,L,4,24).transpose(1,2)
        def rotate(v):return T.view_as_real(T.view_as_complex(v.contiguous().reshape(B,L,4,12,2))*phase).flatten(-2).transpose(1,2)
        Q,K=(split(q),split(k)) if m=='S' else (rotate(q),rotate(k))
        return F.scaled_dot_product_attention(Q,K,split(v),is_causal=True).transpose(1,2).reshape(B,L,H)
    if m=='S':
        x=x+w['pos.weight'][:L]
        for i in range(3):
            root=f'layers.{i}.'
            qkv=F.linear(normal(x,root+'norm.weight'),w[root+'qkv.weight']).chunk(3,dim=-1)
            x=x+F.linear(attention(*qkv),w[root+'out.weight'])
            y=F.linear(normal(x,root+'norm2.weight'),w[root+'ff.0.weight'])
            x=x+F.linear(F.gelu(y),w[root+'ff.2.weight'])
        final=normal(x,'layers.3.weight')
    else:
        rad=T.arange(L,dtype=dtype)[:,None]*10000**(-T.arange(12,dtype=dtype)/12)
        phase=T.polar(T.ones_like(rad),rad)[:,None,:]
        for i in range(5):
            root=f'blocks.{i}.'
            qkv=F.linear(normal(x,root+'norm1.weight'),T.cat([w[root+'attn.w'+k+'.weight'] for k in 'qkv'])).chunk(3,dim=2)
            x=x+F.linear(attention(*qkv),w[root+'attn.wo.weight'])
            gate,up=F.linear(normal(x,root+'norm2.weight'),T.cat([w[root+'mlp.w_'+k+'.weight'] for k in ['gate','up']])).chunk(2,dim=2)
            x=x+F.linear(up*F.silu(gate),w[root+'mlp.w_down.weight'])
        final=normal(x,'norm_f.weight')
    return F.linear(final[:,1:],table)

def batches(m,seqs):
    # Sort to limit padding; restore original indices using indices t. Inputs contain both start tokens.
    order=sorted(range(len(seqs)),key=lambda i:len(seqs[i]))
    for a in range(0,len(order),48):
        t=order[a:a+48]; n=max(len(seqs[i]) for i in t)
        x=T.tensor([ini[m]+seqs[i]+[0]*(n-len(seqs[i])) for i in t])
        mask=T.arange(n)[None,:]<T.tensor([len(seqs[i]) for i in t])[:,None]
        yield t,logits(m,x[:,:-1])[mask],x[:,2:][mask],mask

def baseline(m,seqs):
    marginal=T.zeros(emb[m].size(0),dtype=T.double); N=0
    for _,logit,_,_ in batches(m,seqs):
        marginal+=T.softmax(logit,-1).sum(0);N+=logit.size(0)
    assert abs(marginal.sum().item()-N)<1e-5 and N==sum(map(len,seqs))
    stat=T.load(src/f'stats-{folders[m].name}.pt',weights_only=True,map_location='cpu')
    assert N==stat['steps']; err=(marginal-stat['odds']).abs().max().item()/N
    print(m,'unmasked mean predictions recomputed from',f'{N:,}','prefixes; max deviation from stored marginals',f'{err:.3g}',flush=True)
    assert err<1.e-10
    return (marginal/N).log()

def scores(m,lines,logfreq):
    names=[]; ids=[]
    for s in lines:
        seq=encode(m,s)
        if seq:names.append(s);ids.append(seq)
    vals={}
    for t,z,targets,mask in batches(m,ids):
        token=-F.cross_entropy(z,targets,reduction='none')-logfreq[targets]
        acc=T.zeros_like(mask,dtype=T.double); acc[mask]=token
        av=acc.sum(1)/mask.sum(1)
        vals.update((names[i],v) for i,v in zip(t,av.tolist()))
    return vals

def test(m,hits,n,desc):
    p=1-sum(math.comb(n,k)*(.01**k)*(.99**(n-k)) for k in range(hits))
    print(m,desc,hits,'of',n,'p',f'{p:.3f}', 'KNOWS' if p<.01 else 'no excess')
    return p
# Optional verification-only reading of 'its share in the tribute's census':
# empirical shares, no smoothing, with the strictly selected report lines.
if '--realized' in sys.argv:
    print('Additional audit only: realized token frequencies, as distinct from expected token frequencies. No smoothing.')
    ver={s for s,kind in verses().items() if kind!='Music'}
    first={m:Counter(r['text'].partition('\n')[0].strip() for r in poems(m)) for m in 'SP'}
    for m,o in [('S','P'),('P','S')]:
        cnt=T.bincount(T.tensor([k for row in poems(m) for k in row['ids']]),minlength=len(emb[m])).double()
        f=(cnt/cnt.sum()).log()
        sets=[sorted(ver),[s for s in first[o] if usable(s)],[s for s,n in first[m].items() if n>=3 and usable(s)]]
        invalid=0
        for pool,label in zip(sets,['Poem and table lines','other model openings','own repeated openings']):
            coded=[v for s in pool if (v:=encode(m,s))]
            count=sum(not T.isfinite(f[seq]).all().item() for seq in coded)
            invalid+=count
            print(m,label,'lines with zero-frequency token',count,'of',len(coded))
        if invalid:
            print(m,'not all log empirical shares finite: no finite exact replay with this interpretation. Do not silently impute.')
        else:
            obs,cmp,pos=[scores(m,s,f) for s in sets]
            thr=sorted(cmp.values())[int(.99*len(cmp))]
            power=sum(x>thr for x in pos.values())/len(pos)
            print(m,'empirical 99th percentile',f'{thr:.4f}','positive control',f'{power:.4f}')
            test(m,sum(x>thr for x in obs.values()),len(obs),'empirical shares, Music removed')
    print('Realized-share diagnostic complete; stock',hashf(paths['D']))
    sys.exit(0)
# Check the archived S card, fetching nothing. Do not print generated text.
x=T.tensor([ini['S']]*32);rng=T.Generator().manual_seed(104)
for step in range(30):
    z=logits('S',x,T.float32)[:,-1]/.8; z[:,:2]=-T.inf
    x=T.cat([x,T.multinomial(T.softmax(z,-1),1,generator=rng)],dim=1)
card=(sources/'huggingface/sksq96--Daughter-600K__README.md').read_text()
ex='\n'.join(s[2:].rstrip() for s in card.splitlines() if s.startswith('> ')).splitlines()[:3]
assert decode('S',x[16,2:].tolist())=='\n'.join(ex)
print('S card independently regenerated at seed 104, batch 32, index 16: PASS')
ver=verses(); braille=lambda s:bool(re.search('[\u2800-\u28ff]',s))
print('D61 line pool',len(ver),dict(Counter(ver.values())),'Braille-bearing report lines',sum(map(braille,ver)))
first={m:Counter(r['text'].partition('\n')[0].strip() for r in poems(m)) for m in 'SP'}
for m,o in [('S','P'),('P','S')]:
    lp=baseline(m,[row['ids'] for row in poems(m)])
    comp=scores(m,[s for s in first[o] if usable(s)],lp)
    own=scores(m,[s for s,n in first[m].items() if n>=3 and usable(s)],lp)
    obs=scores(m,ver,lp)
    cut=sorted(comp.values())[int(len(comp)*.99)]
    power=sum(v>cut for v in own.values())/len(own)
    print(m,'comparison openings',f'{len(comp):,}','99th percentile',f'{cut:.2f}','repeated >=3',len(own),'above cut',f'{power:.3f}','bar 0.5',power>=.5)
    assert power>=.5
    hits=lambda d:sum(v>cut for v in d.values())
    p=test(m,hits(obs),len(obs),'as implemented')
    assert (len(obs),hits(obs),f'{power:.3f}',f'{p:.3f}')==({'S':(94,1,'0.902','0.611'),'P':(251,0,'1.000','1.000')}[m])
    slim={s:v for s,v in obs.items() if ver[s]!='Music'}
    p=test(m,hits(slim),len(slim),'verification only, Poem works + Darwin/Popper translations (Music removed)')
    assert p>=.01
    # Follow the already-declared English-line normalization on the literal English portions; no Braille art.
    strip=lambda s:re.sub('[\u2800-\u28ff]+','',s).strip()
    english_only=scores(m,dict.fromkeys(strip(s) for s in ver if ver[s]!='Music'),lp)
    test(m,hits(english_only),len(english_only),'sensitivity only, also remove Braille art and deduplicate')
    print(m,'encoded line lengths with Braille',len([s for s in obs if braille(s)]),'scoreable; affected leading byte tokens for P, not S word encoding')
print('C3 independent replay complete; stock',hashf(paths['D']))
