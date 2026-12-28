"""D184 generation. Run dpy generate.py then dpy analyze.py from this folder.
Float64 cache layout, Exp draws, pair gate and circular placebo adapted from
D114 generate.py. Additional gates are active only on prospective third lines.
"""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import hashlib, time, json, math, os, re
from collections import Counter, defaultdict
ROOT=Path(__file__).resolve().parent
assert Path.cwd()==ROOT
sys.path.insert(0,str(ROOT.parents[1]))
from tools.common import load,WDIR
import torch
from daughter import rms_norm
torch.set_grad_enabled(False)
torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
T,V,TEMP=80,384,0.85
CAL,NC,START,N=184270001,4096,184280001,16384
MOON='月兒'; SEP='~。，？！ \n'
SPL=re.compile('['+re.escape(SEP)+']')
EXPECTED='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
REG='f2067409176f8bc5de76bab70ff00794e8df70337ab257699025bdeada6c02cd'
WF=Path(WDIR)/'model.safetensors'
def sha(f): return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def say(*a):
    print(*a,flush=True); print(*a,file=log,flush=True)

def lines(text):
    out=defaultdict(Counter); s=0; start=0
    for t,c in enumerate(text):
        if c in SEP:
            if start<t: out[text[start:t]][s]+=1
            start=t+1
            if c=='~': s+=1
    return out

def opportunities(text,xy):
    eligible=[]; hits=0; start=0
    for t,c in enumerate(text):
        if c in SEP:
            hits+=text[start:t]==xy
            if c=='~': hits=0
            if hits==2 and t<=T-3: eligible.append(t)
            start=t+1
    return eligible

def oracle(x):
    z=x.rsplit('~',1)[-1]
    if not z or z[-1] in SEP: return set()
    cnt=Counter(b for a,b in zip(z,z[1:]) if a==z[-1] and b not in SEP)
    return {b for b,n in cnt.items() if n>=2}

def danger(ids,word):
    L=ids.size(1)
    last=torch.where(ids==0,torch.arange(L),-1).amax(1,keepdim=True)
    ok=(ids[:,:-1]==ids[:,-1:]) & (torch.arange(1,L)>last) & word[ids[:,-1:]] & word[ids[:,1:]]
    return ids.new_zeros((len(ids),V)).scatter_add_(1,ids[:,1:],ok.long())>=2

def law(p):
    lp=p.log(); lp[...,1]=-torch.inf
    return (lp/TEMP).softmax(-1)

def arc(mass,budget,u):
    right=mass.cumsum(1); top=right[:,-1:]; left=right-mass
    a=top*u; b=a+budget
    z=(torch.minimum(right,b)-torch.maximum(left,a)).relu()+(torch.minimum(right,b-top)-left).relu()
    return torch.minimum(mass,z).masked_fill(budget==0,0)

def unif(s):
    return torch.rand(T,generator=torch.Generator().manual_seed(s+2000000000))

def noise(seeds):
    e=torch.empty(len(seeds),T,V)
    for i,s in enumerate(seeds):
        g=torch.Generator().manual_seed(s)
        for row in e[i]: row.exponential_(1,generator=g)
    return e

def fixtures(m,word):
    for text,expect in [('~月兒。月兒，\n月兒，月兒。',[6,7]),('~月兒。月兒~月兒。',[]),('~月兒 月兒！月', [6]),('~月兒來。月兒。',[])]:
        assert opportunities(text,MOON)==expect
    assert lines('~月兒。月兒~月兒。月兒')[MOON]=={1:2,2:1}
    for s,b in [('~來來來','來'),('~月兒月兒~月',''),('~月，兒月。兒月',''),('~月兒 月兒\n月','兒')]:
        got=danger(torch.tensor([m.encode(s)]),word)[0].nonzero().ravel().tolist()
        assert set(m.decode(got))==set(b)==oracle(s)
    mass=torch.tensor([[.25,0.,.5,.25]]).repeat(1000,1)
    cuts=arc(mass,torch.full((1000,1),.4),torch.arange(1000)[:,None]/1000)
    assert (cuts.mean(0)-mass[0]*.4).abs().max()<1e-12
    assert (cuts[900]-torch.tensor([.25,0.,.05,.1])).abs().max()<1e-12
    say('PASS fixtures line closure, whitespace, reset, overlaps, eligibility and arc')

def validate(m,paths,records,arms,xy,us):
    """Full forward on separately recomputed prefixes; subtract edited slots directly from stock."""
    k=len(records); err=0.; active=pairn=0
    cache={}; stock=m.forward(paths[:,:T],cache).exp(); copies=cache['copy']
    for i,row in enumerate(paths.tolist()):
        text=m.decode(row); a=arms[i//(k//len(arms))]
        for t in range(T):
            if a=='S': continue
            pp=text[:t+1]; ban=oracle(pp); pairn+=bool(ban)
            mass=copies[i,t,:t+1].tolist()
            cut=[p if c in ban else 0. for p,c in zip(mass,pp)]
            if a in ('T','R') and pp[-1] in SEP and t<=T-3 and SPL.split(pp.split('~')[-1]).count(xy)==2:
                assert not ban; active+=1
                cut=[p if c==xy[0] else 0. for p,c in zip(mass,pp)]
                if a=='R':
                    eligible=[p if c not in SEP else 0. for p,c in zip(mass,pp)]
                    need=sum(cut); skip=us[i,t].item()*sum(eligible); cut=[0.]*len(pp)
                    for j,p in enumerate(eligible+eligible):
                        if need<=0: break
                        take=min(need,max(0.,p-skip)); cut[j%len(pp)]+=take
                        need-=take; skip=max(0.,skip-p)
                    assert abs(need)<1e-10
            for j,p in enumerate(cut): stock[i,t,row[j]]-=p
    err=(law(stock.clamp_min(0.))-records).abs().max().item()
    assert err<1e-9 and ('T' not in arms or (active and pairn))
    say('PASS full teacher forward',arms,xy,'paths',k,'draws',k*T,'pair-active',pairn,'extra-active',active,'max sampler error',err)

def batch(m,word,seeds,arms,xy,agg=None,check=False):
    n=len(seeds); B=len(arms)*n; e=noise(seeds); W=m.W
    ids=torch.zeros(B,T+1,dtype=torch.long)
    extra='T' in arms
    if extra:
        assert arms==['T','R']; X,Y=m.encode(xy)
        U=torch.stack([unif(s) for s in seeds]).repeat(2,1)
    else: U=None
    hits=torch.zeros(B,dtype=torch.long); stats=torch.zeros(B,4)
    heads=[f'layers.{l}.heads.{i}' for l in range(2) for i in range(2)]
    K={h:torch.empty(B,T,128) for h in heads+['pointer']}; prev={h:torch.zeros(B,64) for h in K}
    vals={h:torch.empty(B,T,128) for h in heads}
    if check: subset=torch.cat([torch.arange(j*n,j*n+min(n,8)) for j in range(len(arms))]); saved=torch.empty(len(subset),T,V)
    errs=torch.zeros(3)
    def scores(h,head,index):
        k=h @ W[head+'.k'].T; q=h @ W[head+'.q'].T
        K[head][:,t,:64]=prev[head]; K[head][:,t,64:]=k[:,64:]; prev[head]=k[:,:64]
        return torch.bmm(K[head][:,:t+1],q.unsqueeze(2)).squeeze(2)/math.sqrt(128)+W['position.'+str(index)][t,:t+1]
    for t in range(T):
        page=ids[:,:t+1]; cur=page[:,-1]; x=m.embed[cur]
        for l in range(2):
            h=rms_norm(x); z=0
            for i in range(2):
                name=f'layers.{l}.heads.{i}'; a=scores(h,name,i).softmax(1)
                vals[name][:,t]=h @ W[name+'.v'].T
                z=z+torch.bmm(a[:,None,:],vals[name][:,:t+1])[:,0] @ W[name+'.o'].T
            x=x+z
            x=x+(rms_norm(x) @ W[f'layers.{l}.first'].T).relu() @ W[f'layers.{l}.second'].T
        x=rms_norm(x); logits=x @ m.unembed.T+W['bias'][t]
        raw=torch.cat((logits,scores(x,'pointer',2)),1).softmax(1)
        voc,c=raw[:,:V],raw[:,V:]
        if agg is not None and t:
            select=word[cur[:n]] & ~word[page[:n,-2]]
            ix=cur[:n][select]; agg[0].index_add_(0,ix,law(voc[:n][select])); agg[1].index_add_(0,ix,torch.ones_like(ix))
        if arms==['S']: left=c
        else:
            j=n if arms[0]=='S' else 0
            ban=danger(page[j:],word).gather(1,page[j:]); left=c.clone(); left[j:].masked_fill_(ban,0.)
        if extra:
            if t>=3:
                hits+=(~word[page[:,-4]] & (page[:,-3]==X) & (page[:,-2]==Y) & ~word[cur]).long()
            hits.masked_fill_(cur==0,0)
            risk=(hits==2)& ~word[cur] & (t<=T-3)
            if risk.any():
                assert not ban[risk].any()
                target=c*(page==X)*risk[:,None]; budget=target.sum(1,keepdim=True); eligible=c*word[page]
                sham=arc(eligible,budget,U[:,t:t+1]); cut=torch.cat((target[:n],sham[n:]))
                errs=torch.maximum(errs,torch.stack(((sham.sum(1,keepdim=True)-budget).abs().max(),(cut*~word[page]).abs().max(),(cut-c).relu().max())))
                assert cut.min()>=0
                left-=cut; stats[:,0]+=risk; stats[:,1]+=budget[:,0]; stats[:,2]+=(sham*(page==X)).sum(1); stats[:,3]+=cut.sum(1)
        # Omit the common scalar normalizer before log/temperature: it cancels exactly.
        q=law(voc.scatter_add(1,page,left)); assert torch.isfinite(q).all()
        if check: saved[:,t]=q[subset]
        ids[:,t+1]=(q.view(len(arms),n,V)/e[None,:,t]).argmax(2).reshape(-1)
    assert errs.max()<1e-10 and not (ids==1).any()
    if check: validate(m,ids[subset],saved,arms,xy,None if U is None else U[subset])
    text=[m.decode(a) for a in ids.tolist()]; st=stats.tolist()
    return [(s,text[i::n],st[i::n]) for i,s in enumerate(seeds)],errs

def base(m,word,part,start,count,arms):
    agg=(torch.zeros(V,V),torch.zeros(V,dtype=torch.long)); freq=Counter(); data={}
    fn=part+'.jsonl'; b=128//len(arms)
    with open(fn,'w') as f:
        for j in range(0,count,b):
            rows,err=batch(m,word,range(start+j,start+min(j+b,count)),arms,'',agg,j==0)
            if j==0 and part=='eval':
                for seed,txt,st in rows[:8]: assert m.generate('~',T,temperature=TEMP,seed=seed)==txt[0]
                say('PASS stock generate() exact 8/8 evaluation seeds')
            for seed,txt,st in rows:
                assert all(len(t)==T+1 for t in txt)
                data[seed]=txt; freq.update(xy for xy in lines(txt[0]) if len(xy)==2)
                print(json.dumps([seed,*txt],ensure_ascii=False),file=f)
            if (j+b)%2048==0 or j==0: say(part,'seeds',len(data),'elapsed_s',round(time.monotonic()-t0,2))
    assert len(data)==count
    den=agg[1]; sums=agg[0]; assert (den-sums.sum(1)).abs().max()<1e-8
    fb={xy:[freq[xy],int(den[m.id[xy[0]]]),float(sums[m.id[xy[0]],m.id[xy[1]]]/den[m.id[xy[0]]])] for xy in sorted(freq)}
    say(fn,sha(fn),'stock lexical starts',int(den.sum()))
    return data,fb

def ranklines(fb):
    f,_,p=fb[MOON]
    def dist(xy):
        n,_,b=fb[xy]; return math.log2(n/f)**2+((b-p)/.15)**2
    return sorted([xy for xy,(n,k,b) in fb.items() if xy!=MOON and n>=12 and k>=40],key=lambda xy:(dist(xy),xy))

def generate():
    global log,t0
    t0=time.monotonic(); log=open('generation.txt','w')
    say('D184 EIM-1 2026-12-27 EST. D114 exploratory prior: 41 G 45 S / 3072. PREREG.md SHA256',sha('PREREG.md'))
    say('weights before',sha(WF),'generate.py SHA256',sha('generate.py')); assert sha(WF)==EXPECTED and sha('PREREG.md')==REG
    m=load(threads=1); assert m.id['~']==0 and m.c['vocab']==V and m.embed.dtype==torch.float64
    say('dpy CPU',torch.__version__,m.embed.dtype,'threads',torch.get_num_threads(),'nice',os.nice(0),'steps',T,'temperature',TEMP,'~ prompt, 1 masked; tripled = 3+; 2 earlier exact closed XY; room for 3; overlap yes')
    say('calibration S',NC,CAL,CAL+NC-1,'evaluation matched S G T R',N,START,START+N-1)
    word=torch.tensor([c not in SEP+'＊' for c in m.vocab]); fixtures(m,word)
    _,cal=base(m,word,'cal',CAL,NC,['S']); rank=ranklines(cal); panel=[MOON]+rank[:3]
    say('locked calibration: F>=12 starts>=40, rank top 3 by distance, panel',[(xy,cal[xy]) for xy in panel])
    Path('calibration.json').write_text(json.dumps(cal,ensure_ascii=False)); say('calibration.json SHA256',sha('calibration.json'))
    data,ev=base(m,word,'eval',START,N,['S','G'])
    Path('evaluation.json').write_text(json.dumps(ev,ensure_ascii=False)); say('evaluation.json SHA256',sha('evaluation.json'))
    error=torch.zeros(3)
    with open('extra.jsonl','w') as f:
        for xy in panel:
            seeds=[s for s,(stock,g) in data.items() if opportunities(g,xy)]
            for j in range(0,len(seeds),64):
                rows,err=batch(m,word,seeds[j:j+64],['T','R'],xy,None,j==0); error=torch.maximum(error,err)
                for s,txt,st in rows:
                    g=data[s][1]; at=opportunities(g,xy)
                    for k,(a,z) in enumerate(zip(txt,st)):
                        assert int(z[0])==len(opportunities(a,xy)) and abs(z[1]-z[3])<1e-9
                        assert a[:at[0]+1]==g[:at[0]+1]
                        if a!=g:
                            pos=next(i for i in range(len(g)) if g[i]!=a[i]); assert pos-1 in at
                            if not k: assert g[pos]==xy[0]
                    print(json.dumps([xy,s,*txt,st],ensure_ascii=False),file=f)
            say('T,R extra reruns',xy,len(seeds),'paired; unexposed are G by construction, first splits checked')
    say('extra.jsonl SHA256',sha('extra.jsonl'),'max error budget/sign/above allowed',error.tolist())
    Path('poem.txt').write_text(m.generate('~',T,temperature=TEMP,seed=20261227)+'\n')
    say('ritual seed 20261227 outside study; weights after generation',sha(WF)); assert sha(WF)==EXPECTED
    say('GENERATION PASS elapsed_s',round(time.monotonic()-t0,2)); log.close()
if __name__=='__main__': generate()
