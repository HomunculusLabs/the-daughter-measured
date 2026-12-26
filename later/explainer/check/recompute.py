"""Verifier's standalone reconstruction on the page's actual stored draws, no author imports."""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import collections, json, hashlib, os, math, re
here = Path.cwd()
assert here.name=='20261225-burn-explainer-v'
sys.path.insert(0, str(here.parents[1]/'tools'))
from common import load, WDIR
import torch
run = here.with_name('20261225-burn-explainer')
weight = Path(WDIR)/'model.safetensors'
PIN='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def mark(s): print(s,flush=True)

def heads(X, W, parent, idx):
    # Q/K: separately score the character at each source and its predecessor.
    # No use of Daughter._scores. Insert a zero score at j=0 on the older half.
    T=X.shape[1]
    q0,q1=torch.nn.functional.linear(X,W[parent+'.q']).chunk(2,-1)
    k0,k1=torch.nn.functional.linear(X,W[parent+'.k']).chunk(2,-1)
    later=torch.bmm(q1,k1.transpose(1,2))
    older=torch.bmm(q0,k0.transpose(1,2))
    later[:,:,1:]+=older[:,:,:-1]
    # Read the positional penalty directly; future exp terms must underflow to zero.
    return later / math.sqrt(X.shape[2]) + W[f'position.{idx}'][:T,:T]

def independent(m, ids):
    W=m.W
    desc=W['descriptors'].T
    raw=desc @ W['input.meaning'].T + W['input.word'].T
    state=raw[ids]
    width=raw.shape[1]
    scale=lambda z: z / torch.sqrt(torch.linalg.vector_norm(z,dim=-1,keepdim=True).square()/width+1e-6)
    for n in range(2):
        root=f'layers.{n}'
        A=scale(state)
        for h in (0,1):
            name=f'{root}.heads.{h}'
            mix=heads(A,W,name,h).softmax(-1)
            assert mix.triu(diagonal=1).count_nonzero()==0
            transform=W[name+'.o'] @ W[name+'.v']
            state=state + (mix @ A) @ transform.T
        h1=torch.nn.functional.linear(scale(state), W[root+'.first'])
        state=state+torch.nn.functional.linear(h1*(h1>0), W[root+'.second'])
    Z=scale(state)
    vocab=Z @ W['output.word'] + Z @ W['output.meaning'] @ W['descriptors'] + W['bias'][0]
    ptr=heads(Z,W,'pointer',2)
    # Split into two normalized channels and obtain their weights from log odds.
    gate=torch.sigmoid(torch.logsumexp(ptr,2)-torch.logsumexp(vocab,2))
    direct=vocab.softmax(-1)*(1-gate[:,:,None]); pos=ptr.softmax(-1)*gate[:,:,None]
    assert pos.triu(diagonal=1).count_nonzero()==0
    # Aggregate by token, not position.
    merged=direct.clone()
    for i,row in enumerate(ids):
        for j,y in enumerate(row.tolist()): merged[i,:,y]+=pos[i,:,j]
    return direct,pos,gate,merged,raw,desc

def han(c):return '\u4e00'<=c<='\u9fff'
@torch.inference_mode()
def audit():
    mark(f'weight sha256 start {digest(weight)}');assert digest(weight)==PIN
    mark(f'page SHA-256 {digest(run/"index.html")}')
    d=json.loads(re.search(r'<script id="data"[^>]*>(.*?)</script>',(run/'index.html').read_text(),re.S)[1]); cards=d['cards']; poems=d['poems']
    m=load(threads=1); mark(f'torch {torch.__version__} | nice {os.nice(0)} | threads {torch.get_num_threads()} | {m.embed.device} {m.embed.dtype}')
    assert torch.get_num_threads()==1 and os.nice(0)==15 and m.embed.device.type=='cpu'
    assert len(poems)==6 and d['temp']==0.85
    texts=[m.generate('~',80,temperature=0.85,seed=s) for s in range(20261225,20261231)]
    for i,(p,t) in enumerate(zip(poems,texts)):
        assert p['text']==t and p['seed']==20261225+i and len(t)==81 and '＊' not in t and p['steps'][0] is None and len(p['steps'])==len(t)
    assert texts[0].encode()==(run/'poem.txt').read_bytes()
    mark('exact stock generation 6/6, bare ~, 80 draws, 0.85, 20261225–20261230; poem.txt byte exact')
    ids=torch.tensor([m.encode(t) for t in texts]); X=ids[:,:-1]; Y=ids[:,1:]
    direct,pos,gates,total,raw,desc=independent(m,X)
    assert [x['c'] for x in cards]==m.vocab and len(set(m.vocab))==384 and len(d['themes'])==96
    assert raw.shape==desc.shape==(384,128)
    # Derive counts from relative odds, checking the constant bias over all positions.
    B=m.W['bias'];assert B.shape==(128,384) and not (B.diff(dim=0)!=0).any()
    bs=B[-1].softmax(-1); unround=bs/bs.min(); residual=(unround-unround.round()).abs().max().item()
    census=[int(round(v))-1 for v in unround.tolist()]
    assert residual<0.01 and census==[card['n'] for card in cards]
    zero=''.join(m.vocab[i] for i,n in enumerate(census) if n==0)
    mark(f'census {sum(census):,}; ~ {census[0]:,}; ＊ {census[1]:,}; zero {zero}; 128 identical rows, residual {residual:.12g}')
    assert (sum(census),census[0],zero)==(57330,1689,'貓幸')
    assert all((total[:,:,m.id[c]]>0).all() for c in zero)
    uses=collections.Counter(''.join(t[1:] for t in texts)); tagsets=[]
    for card,row in zip(cards,desc.tolist()):
        assert card['sample']==uses[card['c']] and han(card['c'])==bool(card['py'])
        tags=[k for k,v in enumerate(row[:96]) if v>.3]; assert tags==card['tags']; tagsets.append(tags)
    assert set(sum(tagsets,[]))==set(range(96))
    mark(f'{len(cards)} cards | {len(set(sum(tagsets,[])))} tags | {len(sum(tagsets,[])):,} memberships | {sum(map(han,m.vocab))} Han | {len(uses)} distinct generated tokens')
    for key,space in [('near',raw),('fixed',desc)]:
        # independently obtain cosine via Euclidean distance between unit points
        unit=space/space.norm(dim=-1,keepdim=True); cosine=1-torch.cdist(unit,unit,compute_mode='donot_use_mm_for_euclid_dist').square()/2
        worst=0; correct=0
        for i,cs in enumerate(cosine.tolist()):
            cs[i]=-10
            top=sorted(range(len(cs)),key=lambda k:round(cs[k],12),reverse=True)[:6]
            assert [j for j,v in cards[i][key]]==top, (key,i,cards[i][key],top)
            for j,v in cards[i][key]:
                worst=max(worst,abs(v-cs[j]));assert round(cs[j],5)==v;correct+=1
        mark(f'{key} {correct} exact neighbor IDs and 5-digit cosines | worst rounding {worst:.12g}')
    sample=total.pow(1/0.85);sample[:,:,1]=0; sample/=sample.sum(dim=2,keepdim=True)
    assert all((sample[:,:,m.id[c]]>0).all() for c in zero)
    worst=collections.defaultdict(float)
    def check(key,diff):
        val=float(abs(diff)); assert math.isfinite(val) and val<1e-9,(key,diff)
        worst[key]=max(worst[key],val)
    check('conservation',(total.sum(2)-1).abs().max());check('gate',(pos.sum(2)-gates).abs().max())
    # Original one-prefix stock calls never see the target or later tokens.
    for step in range(1,81):
        cache={};stock=m.forward(X[:,:step],cache).exp()[:,-1]
        check('raw_all',(total[:,step-1]-stock).abs().max());check('pos_all',(pos[:,step-1,:step]-cache['copy'][:,-1]).abs().max())
    nsrc=nfirst=nrepeat=strong=weak=shift=budgetwrong=0
    for b,(p,text) in enumerate(zip(poems,texts)):
        reps={}; prev=0; gen=torch.Generator().manual_seed(p['seed'])
        for r,y in enumerate(Y[b].tolist()):
            t=r+1; s=p['steps'][t]; assert y==s['id']; char=text[t]
            assert int(torch.multinomial(sample[b,r],1,generator=gen))==y
            src=[j for j,ch in enumerate(text[:t]) if ch==char]; nsrc+=len(src)
            assert [j for j,w in s['src']]==sorted(src,key=lambda j:-pos[b,r,j].item())
            for j,w in s['src']: check('source',w-pos[b,r,j].item())
            peak=int(pos[b,r].argmax()); assert s['peak'][0]==peak<t; check('peak',s['peak'][1]-pos[b,r,peak].item())
            k=float(pos[b,r,src].sum()); pr=float(total[b,r,y]); v=float(direct[b,r,y]); a=k/pr
            gate=float(gates[b,r]); draw=float(sample[b,r,y]); check('balance',k+v-pr)
            for field,computed in dict(k=k,p=pr,v=v,share=a,budget=gate,draw=draw).items(): check(field,computed-s[field])
            if not src:
                nfirst+=1;assert k==0 and s['share']==0
            elif han(char):
                nrepeat+=1;strong+=a>.5;weak+=a<.1;reps[t]=a
            shift+=abs(a-prev)>1e-9;budgetwrong+=abs(a-gate)>1e-9;prev=a
            if b==0 and t in (3,5,10):
                mark(f'{p["seed"]} step {t} {char} | {len(src)} sources {src} | raw {pr:.12g} = vocab {v:.12g} + copies {k:.12g} | share {a:.1%} | budget {gate:.1%} | sampling {draw:.3%}')
        assert (max(reps,key=reps.get),min(reps,key=reps.get))==(p['high'],p['low'])
        mark(f'{p["seed"]}: strongest {p["high"]} {text[p["high"]]} {max(reps.values()):.1%}; faintest {p["low"]} {text[p["low"]]} {min(reps.values()):.1%}')
    mark(f'{Y.numel()} verified draws (including mask/temp replay) | first {nfirst} | matching links {nsrc:,} | repeated Han {nrepeat} | >50% {strong} | <10% {weak}')
    mark('error limit 1e-09; maximum absolute errors '+str(dict(worst)))
    mark(f'controls caught at 1e-09: shifted shares {shift}/{Y.numel()}, budget-as-share {budgetwrong}/{Y.numel()}; missing −1 gives {sum(census)+len(census):,}, mismatches {sum(i+1!=x["n"] for i,x in zip(census,cards))}/{len(cards)}')
    assert (nfirst,nsrc,nrepeat,strong,weak)==(172,1363,185,93,43) and shift>0 and budgetwrong>0
    mark('PASS independent model reconstruction and controls')
try: audit()
finally:
    mark('weight sha256 end '+digest(weight));assert digest(weight)==PIN
