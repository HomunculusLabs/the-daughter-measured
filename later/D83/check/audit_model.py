"""D83-v verification. No imports from the D83 run. One masked tree per poem:
node (j,0) = actual token j; node (j,1) = artificial 愛 after actual j.
Attention is ordinary full attention with a tree ancestry mask and lagged keys
from the parent index. No shared counterfactual KV code with D83.
"""
import sys, time, os, json, hashlib, re, itertools, math
sys.dont_write_bytecode=True
sys.stdout.reconfigure(line_buffering=True)
from pathlib import Path
sys.path.insert(0,str(Path.cwd().parents[1]))
from tools.common import load, WDIR
import torch as t
import torch.nn.functional as F
t.set_default_dtype(t.float64)
t.set_grad_enabled(False)
start=time.monotonic()
def elapsed(): return f'{time.monotonic()-start:.1f}s'
src=Path('../20261225-burn-D83')
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
weights=Path(WDIR)/'model.safetensors'
def integrity(label):
    v=sha(weights); r=sha('PREREG.md'); d=sha(src/'stock.jsonl')
    print(label,'sha256 model',v,'D83-v protocol',r,'source stock.jsonl',d, elapsed())
    assert v=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
    assert r=='f2a5b3ce5561fc0e919ae40497939aa5f229b4399568e6592ea8a10850575fd4'
    assert d=='647239e362b3c5efc3c2c7b89f404da385e0d2bd01de1c7fb4f122886e17f71d'
integrity('START '+sys.argv[0]); m=load(threads=1)
w=m.W
assert t.get_num_threads()==1 and m.embed.device.type=='cpu' and m.embed.dtype==t.float64
print('dpy CPU threads', t.get_num_threads(), 'nice',os.nice(0),'dtype',m.embed.dtype)
A,N,I,P,Y,M,G=m.encode('愛你我疼也月給')
V,D=m.embed.shape
assert (V,D)==(384,128) and m.id['＊']==1 and m.id['~']==0
poems=[json.loads(l) for l in (src/'stock.jsonl').read_text().splitlines()]
assert all(s[0]=='~' and len(s)==81 and all(c in m.id and c!='＊' for c in s) for s in poems)
Z=t.tensor([m.encode(s) for s in poems]); n=len(Z); assert n==2048
sels={'whole':slice(None),'early':slice(None,n//2),'late':slice(n//2,None)}
print('D83 bare ~',n,'pages 80 draws 0.85 seeds 83000001 83002048; bootstrap 2000 whole-poem 95% percentile; halves 1024')
real=Z[:,1:-1]==A; obs=real & (Z[:,2:]==N); nr=real.sum(-1).double()
print('starts',real.numel(),'natural',int(real.sum()),'observed',int(obs.sum()),'per page',f'{obs.sum()/n:.6f}')
assert all(sum((p[1:-1].count('愛'),-int(a)))==0 and p.count('愛你')==int(b) for p,a,b in zip(poems,nr,obs.sum(-1)))
card=w['descriptors']; bias=w['bias'][0]; assert (w['bias']==bias).all()
def parts(field):
    proj=w[field+'.meaning']; return (card[:96].T@proj[:,:96].T,card[96:].T@proj[:,96:].T,w[field+'.word'].T)
it,iss,iw=parts('input'); ot,oss,ow=parts('output'); ic=it+iss; oc=ot+oss
assert (ic+iw-m.embed).abs().max()<1e-13 and (oc+ow-m.unembed).abs().max()<1e-13

def f(x): return f'{float(x):.6f}'
def seq(*x): return ' '.join(map(f,x))
def scaled(x): return x*t.rsqrt((x*x).sum(-1,keepdim=True)/D+1e-6)
def sample(p):
    y=p**(1/0.85); y[...,1]=0.; return y/y.sum(-1,keepdim=True)
def boot(size,salt=0): return t.randint(size,(2000,size),generator=t.Generator().manual_seed(20261225+salt))
def ci(ix,x,y=None):
    draw=x[ix].mean(1)
    if y is not None: draw=draw/y[ix].mean(1)
    low,high=t.quantile(draw,t.tensor([.025,.975])); return f'{f(x.mean() if y is None else x.sum()/y.sum())} [{f(low)}, {f(high)}]'
def stock(z):
    c={}; p=m.forward(z,c).exp(); cp=t.zeros_like(p).scatter_add_(2,z[:,None,:].expand_as(c['copy']),c['copy'])
    v=p-cp; return p,cp,v,v/v.sum(-1,keepdim=True)
def close(x,y,msg=''):
    err=(x-y).abs().max().item(); assert err<1e-9,(msg,err);return err

def precompute():
    # V and O have no nonlinearity between them; project their product in advance.
    pars={}
    for l,h in itertools.product(range(2),repeat=2):
        key=f'layers.{l}.heads.{h}.'
        pars[l,h]=t.cat([w[key+'q'],w[key+'k'],w[key+'o']@w[key+'v']]).T.contiguous()
    return pars
par=precompute()
def ff(x,l): return x+F.linear(F.relu(F.linear(scaled(x),w[f'layers.{l}.first'])),w[f'layers.{l}.second'])
def tree(T):
    j=t.arange(2*T); p=j//2+j%2
    # Every node sees itself plus real ancestors; a forced node has no descendants.
    allow=((j[None,:]%2==0)&(j[None,:]<j[:,None]))|t.eye(2*T,dtype=t.bool)
    prev=(p-1)*2; prev[0]=2*T
    pe=[w[f'position.{i}'][p[:,None],p[None,:]].masked_fill(~allow,-t.inf) for i in range(3)]
    def att(q,k,h):
        lag=F.pad(k[...,:D//2],(0,0,0,1)).index_select(1,prev)
        kv=t.cat([lag,k[...,D//2:]],-1)
        return t.baddbmm(pe[h].unsqueeze(0),q,kv.transpose(1,2),alpha=D**-.5)
    return att

def run_tree(ids,emb,off,att):
    x=emb[ids]
    for l in range(2):
        if f'L{l}'==off: continue
        r=scaled(x)
        for h in range(2):
            if f'L{l}H{h}'==off:continue
            q,k,v=(r@par[l,h]).chunk(3,-1)
            x=x+t.bmm(att(q,k,h).softmax(-1),v)
        if f'L{l}MLP'!=off: x=ff(x,l)
    return scaled(x)

def mixed(ids,r,logits,att):
    # Normalize the two weight sets separately, multiply by partition shares.
    s=att(F.linear(r,w['pointer.q']), F.linear(r,w['pointer.k']),2)
    gate=(s.logsumexp(-1,keepdim=True)-logits.logsumexp(-1,keepdim=True)).sigmoid()
    cp=t.zeros_like(logits).scatter_add_(2,ids[:,None,:].expand_as(s),s.softmax(-1)*gate)
    floor=logits.softmax(-1); v=(1-gate)*floor
    return v+cp,cp,v,floor

def verify_corpus():
    for j in (0,44,221,611,1024,1357,1902,2047):
        assert poems[j]==m.generate('~',80,temperature=.85,seed=83000001+j)
        print('independent generate PASS',83000001+j)
    assert m.generate('~',80,temperature=.85,seed=20261225)+'\n'==(src/'poem.txt').read_text()
    print('ritual 20261225 matches stock')
    e=(t.exp(bias-bias.min())).round(); b=(e.float()/e.float().mean()).double().log().float().double()
    print('D17 recovered total',int((e-1).sum()),'~',int(e[0]-1),'round after div maxerr',close(b,bias),'double division maxerr',f'{((e/e.mean()).log().float().double()-bias).abs().max():.3g}')
    assert (e-1).sum()==57330 and e[0]==1690
    post=t.tensor([m.encode('~花兒明年我唱千年，愛你。愛你。愛')]); p,cp,v,fl=stock(post)
    print('D30 vocabulary, copy, total, floor',seq(*(x[0,-1,N] for x in (v,cp,p,fl))))

def direct():
    lookup=(scaled(m.embed)@m.unembed.T+bias).softmax(-1); val=lookup[A,N]
    print('A bare 你',f(val),'rank by cue',int((lookup[:,N]>=val).sum()),'of',V,'order',m.decode(lookup[:,N].topk(4).indices.tolist()),'P>=0.50',int((lookup[:,N]>=.5).sum()),'favorite',m.vocab[int(lookup[A].argmax())])
    prior=bias.softmax(0); print('A count-only raw 愛,你,pairs',seq(prior[A],prior[N],prior[A]*prior[N]*real.size(1)))
    for i,x in [('all',m.embed),('card',ic),('own',iw)]:
        for j,u in [('all',m.unembed),('card',oc),('own',ow)]:
            print('X1',i,j,f((u@scaled(x[A])+bias).softmax(0)[N]))
    return lookup

def measures():
    verify_corpus(); lookup=direct(); ix=boot(n); T=80; att=tree(T)
    def report(name,a,b):
        results[name]=(a.sum(1),(real*b).sum(1))
        print('floor',name,'starts/pairs/weighted b/natural b',seq(a.sum()/n,(a*b).sum()/n,(a*b).sum()/a.sum(),(real*b).sum()/nr.sum()),elapsed())
    results={}; votes={s:{} for s in sels}
    report('lookup',lookup[Z[:,:-2],A],lookup[A,N].expand_as(real))
    prior_seen=(Z[:,:-2]==A).cumsum(-1)>0
    for arm in ('intact','no-card','no-own','L0H0','L0MLP','L0','L1'):
        print('starting arm',arm,elapsed()); bank={}; natural_y=[]; extras=[]; cues=[]; ledgers=[]; natural_r=[]; gate_error=0.
        emb,out={'no-card':(iw,ow),'no-own':(ic,oc)}.get(arm,(m.embed,m.unembed))
        def push(tag,u):
            bank.setdefault(tag,[]).append(t.stack([u[:,:-2:2,A],u[:,1:-1:2,N]],0))
        for j in range(0,n,24):
            z=Z[j:j+24,:T]; mask=real[j:j+24]; ids=t.stack([z,t.full_like(z,A)],2).flatten(1)
            r=run_tree(ids,emb,arm,att); lg=r@out.T+bias
            if arm in ('intact','no-own'):
                p,cp,v,fl=mixed(ids,r,lg,att)
                for name,u in [('raw',p),('copy',cp),('vocab',v),('floor',fl),('sample',sample(p)),('muted',sample(fl))]: push(name,u)
                if arm=='intact':
                    push('no-count',(lg-bias).softmax(-1))
                    cues.append(fl[:,2::2,N].clone()); ra=r[:,:-2:2][mask]; rb=r[:,1:-1:2][mask]; natural_r.append(rb)
                    ledger=[]
                    for h,a,b in ((ra,A,P),(rb,N,I)):
                        terms=t.stack([h@(u[a]-u[b]) for u in (ot,oss,ow)],-1)
                        total=h@(out[a]-out[b])+bias[a]-bias[b]; close(terms.sum(-1)+bias[a]-bias[b],total)
                        ledger.append(t.cat([terms,total[:,None]],-1))
                    ledgers.append(t.stack(ledger))
                    gate_error=max(gate_error,close(r[:,1:-1:2][mask],r[:,2::2][mask]))
                    if j==0:
                        for a,b in zip((p,cp,v,fl),stock(z[:6])): gate_error=max(gate_error,close(a[:6,::2],b))
                        for k in (0,1,2,7,19,39,58,78):
                            q=F.pad(z[:6,:k+1],(0,1),value=A)
                            for a,b in zip((p,cp,v,fl),stock(q)): gate_error=max(gate_error,close(a[:6,2*k+1],b[:,-1]))
            else: push('floor',lg.softmax(-1))
        d={tag:t.cat(vv,1) for tag,vv in bank.items()}
        report(arm,*d['floor'])
        if arm=='intact':
            print('stock.forward/cache & literal forced 愛 on 6 pages x 8 lengths, all natural twin states, maxerr',f'{gate_error:.3g}')
            report('no-count',*d['no-count'])
            for j,(a,b) in enumerate(((A,P),(N,I))):
                mu=t.cat(ledgers,1)[j].mean(0)
                print('leg',j+1,'ledger output tags sound own bias total',*(f'{v:+.6f}' for v in (*mu[:3],bias[a]-bias[b],mu[-1])))
            cuep=t.cat(cues); probs=t.stack([cuep[Z[:,1:-1]==c].mean() if (Z[:,1:-1]==c).any() else t.tensor(-1.) for c in range(V)])
            for u in probs.topk(4).indices: print('A natural',m.vocab[u],int((Z[:,1:-1]==u).sum()),f(probs[u]))
            fl=d['floor']; bsum=(fl[1]*real).sum(1)
            print('A floor',ci(ix,bsum,nr),'bare/full',ci(ix,lookup[A,N]*nr,bsum))
            for u in (Y,I): print('raw p(愛) after',m.vocab[u],f(fl[0][Z[:,:-2]==u].mean()))
            rb=t.cat(natural_r); active=(card[:96,N]>.3).nonzero().flatten().tolist()
            for tag in ['card','own']+active:
                outfix=m.unembed.clone()
                if tag=='card': outfix[N]=ow[N]
                elif tag=='own': outfix[N]=oc[N]
                else:
                    desc=card[:,N].clone(); desc[tag]=card[tag].min(); outfix[N]=ow[N]+w['output.meaning']@desc
                print('output 你 removal',tag,f((rb@outfix.T+bias).softmax(-1)[:,N].mean()))
            for s,sl in sels.items():
                bare=lookup[A,N]; ratio=bare*nr[sl].sum()/bsum[sl].sum()
                votes[s]['A']=int(bare>=.50 and ratio>=.80 and (lookup[:,N]>=bare).sum()<=.05*V)
                print('A',s,'bare/full',f(ratio))
            for k,v in itertools.product(('vocab','copy'),repeat=2):print('path',k,v,f((d[k][0]*d[v][1]).sum()/n))
            for sub,mask in [('no earlier 愛',~prior_seen),('earlier 愛',prior_seen)]:
                print('raw entry displaced and returned',sub,seq((fl[0]-d['vocab'][0])[mask].sum()/n,d['copy'][0][mask].sum()/n))
            for on,off in [('raw','floor'),('sample','muted')]:
                both,aoff,boff,none=[d[x][0]*d[y][1] for x,y in [(on,on),(off,on),(on,off),(off,off)]]
                print(on,'both on, first muted, second muted, both muted',seq(*(s.sum()/n for s in (both,aoff,boff,none))))
                entry=((aoff-both)+(none-boff))/2; diff=(none-both).sum(1); e=entry.sum(1); prev=(entry*~prior_seen).sum(1)
                print(on,'gain, entry, completion',seq(diff.mean(),e.mean(),(diff-e).mean()),'entry share',ci(ix,e,diff),'before fraction',ci(ix,prev,e))
                if on=='sample':
                    for s,sl in sels.items():
                        g=diff[sl].sum(); x=e[sl].sum(); y=prev[sl].sum()
                        votes[s]['E']=int(g>0 and 2*x>g and 2*y>x)
                        print('E',s,seq(diff[sl].mean(),x/g,y/x))
        if arm=='no-own':
            vv=d['vocab'].prod(0).sum(); tot=d['raw'].prod(0).sum(); print('X2 raw copy-involved share, sampler off-minus-on',seq(1-vv/tot,(d['muted'].prod(0)-d['sample'].prod(0)).sum()/n))
            for s,sl in sels.items():
                u=[results[key][0][sl].sum() for key in ('no-count','no-card','no-own')]; v=[results[key][1][sl].sum() for key in ('no-count','no-card','no-own')]
                votes[s]['C']=int(u[0]<u[1] and u[0]<u[2] and v[1]<v[0] and v[1]<v[2])
                print('C',s,'no-count, no-card, no-own starts',seq(*(a/len(nr[sl]) for a in u)),'natural b',seq(*(a/nr[sl].sum() for a in v)),'votes',votes[s])
            print('C margins vs closest alternative',ci(ix,results['no-card'][0]-results['no-count'][0]),ci(ix,results['no-count'][1]-results['no-card'][1],nr))
    print('RESULT',json.dumps(votes)); integrity('END audit_model.py')
if __name__=='__main__': measures()
