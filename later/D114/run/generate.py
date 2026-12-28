"""D114: dpy generate.py. CPU-only incremental writing; no changes to files outside this folder.
Cache layout and shared Exp variates follow D38/dial.py. The circular deletion is
computed on the *live prefix* (also on unchanged stock trajectories for diagnostics).
"""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import hashlib, time, json, math, os
from collections import Counter
ROOT=Path(__file__).resolve().parent
assert Path.cwd()==ROOT
sys.path.insert(0,str(ROOT.parents[1]))
from tools.common import load,WDIR
import torch
from daughter import rms_norm
torch.set_grad_enabled(False)
torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
START, NUM, T, TEMP=114272001,3072,80,0.85
ARMS=['stock','off','gate','random']
V=384
SEP='~。，？！ \n'
EXPECTED='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
REG='524ac0235c4aab0ae1ceff6e164f2f5ad42e953555270f057c91929b68af5a09'
WFILE=Path(WDIR)/'model.safetensors'
def sha(f): return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def say(*a):
    print(*a,flush=True)
    print(*a,file=log,flush=True)

def law(p):
    lp=p.log(); lp[...,1]=-torch.inf
    return (lp/TEMP).softmax(-1)

def danger(ids,word):
    """All characters that complete a third bigram. Current id on RHS may complete previous pair."""
    B,L=ids.shape
    # For a previous occurrence ending j, no ~ can occur from j through the present.
    last=torch.where(ids==0,torch.arange(L),-1).amax(1,keepdim=True)
    ok=(ids[:,:-1]==ids[:, -1:]) & (torch.arange(1,L)>last) & word[ids[:,-1:]] & word[ids[:,1:]]
    c=ids.new_zeros((B,V)).scatter_add_(1,ids[:,1:],ok.long())
    return c>=2

def arc(mass,budget,u):
    """Fractional overlap of [left,right] slots with arc [a,a+budget], including wrap."""
    right=mass.cumsum(1); top=right[:,-1:]; left=right-mass
    a=top*u; b=a+budget
    ans=(torch.minimum(right,b)-torch.maximum(left,a)).relu()+(torch.minimum(right,b-top)-left).relu()
    return torch.minimum(mass,ans)

def edits(ids,c,word,u):
    bad=danger(ids,word); kill=bad.gather(1,ids)
    target=kill*c; amt=target.sum(1,keepdim=True)
    eligible=word[ids]*c
    placebo=arc(eligible,amt,u)
    # Avoid a positive ulp when the budget is exactly zero.
    placebo.masked_fill_(amt==0,0)
    return bad,target,placebo,eligible

def noise(seeds):
    e=torch.empty(len(seeds),T,V); u=torch.empty(len(seeds),T)
    for i,s in enumerate(seeds):
        g=torch.Generator().manual_seed(s)
        for row in e[i]: row.exponential_(1,generator=g)
        u[i].uniform_(generator=torch.Generator().manual_seed(2000000000+s))
    return e,u

def oracle(prefix):
    x=prefix.split('~')[-1]
    if not x or x[-1] in SEP: return set()
    counts=Counter(b for a,b in zip(x,x[1:]) if a==x[-1] and b not in SEP)
    return {b for b,n in counts.items() if n>=2}

def tests():
    tests=[('~愛你。愛你，愛','你'),('~愛你愛你愛','你'),('~愛愛愛','愛'),('~愛愛',''),('~愛你愛你~愛',''),('~愛你愛你。',''),('~愛 你愛 你愛',''),('~愛\n你愛\n你愛',''),('~愛你愛我愛你愛我愛','我你'),('~',''),('~愛你。愛你，愛你。愛','你')]
    for x,b in tests:
        assert 1 not in m.encode(x)
        bad=danger(torch.tensor([m.encode(x)]),word)
        got={m.vocab[i] for i in bad[0].nonzero().flatten().tolist()}
        assert got==set(b)==oracle(x),(x,b,got)
    # Artificial wrap, exact target, exclusion and uniform expected overlap.
    v=torch.tensor([[.25,0.,.5,.25]]).expand(1000,-1)
    amt=torch.full((1000,1),.4); u=torch.arange(1000)[:,None]/1000
    z=arc(v,amt,u)
    assert (z.mean(0)-v[0]*.4).abs().max()<1e-12
    assert (z[900]-torch.tensor([.25,0.,.05,.1])).abs().max()<1e-12
    say('unit PASS bigram cases',len(tests),'uniform grid',len(v),'wrap PASS')

def refcheck(ids,qsave,us,N):
    """Reference: full causal teacher forcing, split vocabulary by subtracting stock copy.
    Prefix oracle string count, independent rotated cumulative mass budget.
    """
    err=0.; ne=0
    for k,name in enumerate(ARMS):
        x=ids[k*N:k*N+8,:T]; cache={}
        pp=m.forward(x,cache).exp(); c=cache['copy']
        edited=pp.clone()
        for i,row in enumerate(x.tolist()):
            txt=m.decode(row)
            for t in range(T):
                victims=oracle(txt[:t+1]); ne+=int(bool(victims))
                mass=c[i,t,:t+1].tolist()
                if name=='off': cut=mass
                elif name=='stock': continue
                else:
                    cut=[p if ch in victims else 0.0 for ch,p in zip(txt,mass)]
                    if name=='random':
                        amounts=[p if ch not in SEP else 0.0 for ch,p in zip(txt,mass)]
                        left=sum(cut); skip=sum(amounts)*us[i,t].item(); cut=[0.]*len(amounts)
                        for j,p in enumerate(amounts+amounts):
                            if left<=0: break
                            take=min(left,max(0.,p-skip)); cut[j%len(amounts)]+=take
                            left-=take; skip=max(0.,skip-p)
                        assert abs(left)<1e-10
                for j,p in enumerate(cut): edited[i,t,row[j]]-=p
        edited=edited.clamp_min(0.)
        q=law(edited/edited.sum(2,keepdim=True))
        err=max(err,(q-qsave[k*N:k*N+8]).abs().max().item())
    assert err<1e-10 and ne>0, (err,ne)
    say('reference PASS full forward 4 arms × 8 × 80 draws max absolute sampler error',err,'trigger rows',ne)

def batch(seeds,validate=False):
    W=m.W; N=len(seeds); B=4*N; E,U=noise(seeds)
    ids=torch.zeros(B,T+1,dtype=torch.long)
    heads=[f'layers.{l}.heads.{i}' for l in range(2) for i in range(2)]
    K={h:torch.zeros(B,T,128) for h in heads+['pointer']}
    prev={h:torch.zeros(B,64) for h in K}
    val={h:torch.zeros(B,T,128) for h in heads}
    sums=torch.zeros(B,12); errs=torch.zeros(3)
    if validate: qsave=torch.empty(B,T,V)
    def scores(h,n,i):
        k=h @ W[n+'.k'].T; q=h @ W[n+'.q'].T
        K[n][:,t,:64]=prev[n]; K[n][:,t,64:]=k[:,64:]; prev[n]=k[:,:64]
        return torch.bmm(K[n][:,:t+1],q.unsqueeze(2)).squeeze(2)/math.sqrt(128)+W['position.'+str(i)][t,:t+1]
    for t in range(T):
        page=ids[:,:t+1]; x=m.embed[page[:,-1]]
        for l in range(2):
            h=rms_norm(x); add=0
            for i in range(2):
                n=f'layers.{l}.heads.{i}'
                a=scores(h,n,i).softmax(1); val[n][:,t]=h @ W[n+'.v'].T
                add=add+torch.bmm(a[:,None,:],val[n][:,:t+1])[:,0] @ W[n+'.o'].T
            x=x+add
            x=x+(rms_norm(x) @ W[f'layers.{l}.first'].T).relu() @ W[f'layers.{l}.second'].T
        x=rms_norm(x); logits=x @ m.unembed.T+W['bias'][t]
        raw=torch.cat([logits,scores(x,'pointer',2)],1).softmax(1)
        vocab,c=raw[:,:V],raw[:,V:]
        bad,target,place,elig=edits(page,c,word,U[:,t:t+1].repeat(4,1))
        remove=torch.cat((torch.zeros_like(c[:N]),c[N:2*N],target[2*N:3*N],place[3*N:]))
        def merge(v,cop,pages):
            out=v.scatter_add(1,pages,cop)
            return out/out.sum(1,keepdim=True)
        p=merge(vocab,c-remove,page); q=law(p)
        errs=torch.maximum(errs,torch.stack([(place.sum(1)-target.sum(1)).abs().max(), (p.sum(1)-1).abs().max(), ((place+target)*(~word[page])).abs().max()]))
        assert (remove<=c).all() and (remove>=0).all()
        if validate: qsave[:,t]=q
        pick=(q.view(4,N,V)/E[None,:,t]).argmax(2).reshape(-1)
        ids[:,t+1]=pick
        sums[:,0]+=bad.any(1); sums[:,1]+=target.sum(1); sums[:,2]+=remove.sum(1)
        sums[:,3]+=(place*bad.gather(1,page)).sum(1); sums[:,4]+=elig.sum(1)
        sums[:,5]+=bad.gather(1,pick[:,None])[:,0]
        sums[:,6]+=(bad*q).sum(1); sums[:,7]+=c.sum(1)
        sums[:,8]+=(c-remove).sum(1)/(1-remove.sum(1))
        # Fixed-page counterfactuals on the entire stock sample (regardless of actual arm divergence).
        for col,cut in enumerate((target,place,c),9):
            d=law(merge(vocab[:N],c[:N]-cut[:N],page[:N]))
            sums[:N,col]+=(d*bad[:N]).sum(1)
    assert errs.max()<1e-10 and not (ids==1).any()
    if validate: refcheck(ids,qsave,U,N)
    ss=sums.tolist(); tt=[m.decode(r) for r in ids.tolist()]
    rows=[dict(seed=s,text=tt[i::N],stats=ss[i::N]) for i,s in enumerate(seeds)]
    return rows,errs

def replay(rows):
    old=m._scores
    def off(x,name,index):
        scores=old(x,name,index)
        return torch.full_like(scores,-torch.inf) if name=='pointer' else scores
    for k in range(2):
        if k: m._scores=off
        try:
            for r in rows[:8]:
                standard=m.generate('~',T,temperature=TEMP,seed=r['seed'])
                assert standard==r['text'][k],(r['seed'],k)
        finally:
            if k: del m._scores
        say('generate() replay',ARMS[k],'8/8 PASS')

if __name__=='__main__':
    t0=time.monotonic(); log=open('generation.txt','w')
    say('D114 / EIM-1 / D38-reread / D42 / 2026-12-27. preregistered SHA256',sha('PREREG.md'))
    say('weights before',sha(WFILE)); assert sha(WFILE)==EXPECTED and sha('PREREG.md')==REG
    m=load(threads=1); assert m.id['~']==0 and m.c['vocab']==V
    word=torch.tensor([ch not in SEP and ch!='＊' for ch in m.vocab])
    say('dpy CPU torch',torch.__version__,'threads',torch.get_num_threads(),'nice',os.nice(0),'dtype',m.embed.dtype)
    say('seed range',START,START+NUM-1,'N',NUM,'P and S pools',NUM//2,'each; arms',ARMS,'texts',4*NUM,'prompt ~ steps',T,'temperature',TEMP,'id 1 masked; pair length 2, occurrence 3+, reset ~, overlap yes')
    say('registered thresholds stock loop -0.040 sham -0.010 refrain -0.020 anaphora -0.010 stuck -0.030 mark +0.080 equivalent ±0.100; CI 95%, 5000 bootstraps, 80% power MDE 2.80 SE')
    tests(); mx=torch.zeros(3)
    with open('poems.jsonl','x') as f:
        for i in range(0,NUM,32):
            rows,err=batch(range(START+i,START+i+32),i==0); mx=torch.maximum(mx,err)
            if i==0: replay(rows)
            for r in rows: print(json.dumps(r,ensure_ascii=False,separators=(',',':')),file=f)
            if i==0 or (i+32)%256==0:
                f.flush(); say('completed seeds',i+32,'elapsed_s',round(time.monotonic()-t0,2))
    say('all rows',4*NUM*T,'max mass mismatch / normalization error / sign deletion',mx.tolist())
    say('poems.jsonl SHA256',sha('poems.jsonl'))
    Path('poem.txt').write_text(m.generate('~',T,temperature=TEMP,seed=20261227)+'\n')
    say('ritual seed 20261227 outside study; weights after',sha(WFILE)); assert sha(WFILE)==EXPECTED
    say('generation PASS')
