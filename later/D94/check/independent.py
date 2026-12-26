"""D94-v. Independent acquisition, fitting, reconstruction, tests. No D94 imports or result inputs.
Run as dpy independent.py. In-memory only except a text log. Same data, RNG streams and
float32 fitting as D94 to make differences interpretable. Uses unmodified stock forward;
intercepts the state passed to _scores instead of implementing the transformer.
"""
import os, sys, time, hashlib, json, gzip, itertools, traceback
from pathlib import Path
from collections import Counter
from types import SimpleNamespace
sys.dont_write_bytecode=True
here=Path(__file__).resolve().parent
assert Path.cwd()==here and here.name=='20261225-burn-D94-v'
os.environ['TMPDIR']=str(here)
sys.path.insert(0,str(here.parents[1]))
start=time.monotonic()
log=Path('independent.txt').open('w',buffering=1)
def say(*msg):
    print(*msg,file=log); print('%7.1fs'%(time.monotonic()-start),*msg,flush=True)
def digest(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
try:
    import torch
    import torch.nn.functional as F
    from tools.common import load, WDIR
    torch.set_num_threads(1); torch.set_num_interop_threads(1); torch.set_grad_enabled(False)
except Exception as e:
    say('blocked:',repr(e)); raise
P=640; L=80; N=P*L; M=256; V=384; D=128; K=6
D70=here.parent/'20261225-xmas-D70'
weights=Path(WDIR)/'model.safetensors'
expected='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
double=torch.float64
def rng(seed): return torch.Generator().manual_seed(seed)
def unit(x): return x/x.norm(dim=-1,keepdim=True)
def interval(vec): return '['+', '.join(f'{q:.5f}' for q in torch.quantile(vec,torch.tensor([.025,.975],dtype=double)))+']'
def table_per_id(x,ids):
    # Grouped sums by scatter along the sample dimension.
    return x.new_zeros(V,x.size(1)).scatter_add_(0,ids[:,None].expand_as(x),x)
def within(x,ids):
    x=x.double()
    return x-(table_per_id(x,ids)/ids.bincount(minlength=V)[:,None].clamp(min=1))[ids]

def readout(net,tokens,state):
    # Separate unnormalised measures; normalise only AFTER pooling copy mass by id.
    W=net.W; n=state.size(1)
    q=F.linear(state,W['pointer.q']); k=F.linear(state,W['pointer.k'])
    k[:,1:,:64]=k[:,:-1,:64].clone(); k[:,0,:64]=0
    ptr=(torch.bmm(q,k.mT)/D**0.5+W['position.2'][:n,:n]).exp().tril()
    raw=(F.linear(state,net.unembed)+W['bias'][:n]).exp()
    raw.scatter_add_(2,tokens[:,None,:].expand_as(ptr),ptr)
    return raw.log()-raw.sum(-1,keepdim=True).log()

def acquire(net):
    corp=D70/'main-stock.jsonl.gz'; sha=digest(corp)
    assert sha=='6d5a47100ab8ab8eb1dfcf82f754bfdfc36c7d53b42b79949b39ba864a65e700' and sha in (D70/'output-stage1.txt').read_text()
    say('D70 main-stock.jsonl.gz',sha,'pointer on temperature 0.85')
    with gzip.open(corp,'rt') as src: items=[json.loads(row) for row in itertools.islice(src,3*P)]
    assert len(items)==len({item['text'] for item in items})==3*P
    ids=[]; h=[]; desc=(net.W['descriptors'].T[:,:96]>.3)
    d15=(here.parent/'20261224-wave2-D15'/'output.txt').read_text().splitlines()
    for tag in range(96):
        j,c,_,_,members=d15[16+tag].split('|')[0].split()
        old=members.replace('␣',' ').replace('⏎','\n')
        assert int(j)==tag and int(c)==len(old) and set(old)==set(net.decode(desc[:,tag].nonzero().flatten()))
    say('D15 >0.3 row membership cross-check: 96/96 incl 2,3,5,20,40')
    pronouns=set(net.decode(desc[:,5].nonzero().flatten()))
    for pos,rec in enumerate(items):
        s=rec['text']
        assert rec['label']=='stock (original weights)' and rec['seed']==70000001+pos and rec['pointer']=='on'
        assert s.startswith('~') and len(s)==81 and 1 not in net.encode(s)
        ids.append(net.encode(s)); seen={'~'}
        for j,letter in enumerate(s[1:],start=1):
            prev=s[j-1]
            h.append([prev==sym for sym in '~\n。我你愛']+[prev in pronouns,letter in seen,letter==prev,j>40]); seen.add(letter)
    all_ids=torch.tensor(ids); all_h=torch.tensor(h,dtype=double)
    # The last norm is shared by vocabulary and pointer. Take its value from the stock call.
    got=[]; stock_scores=net._scores
    def capture(x,name,index):
        if name=='pointer': got.append(x)
        return stock_scores(x,name,index)
    net._scores=capture
    splits=[]; max_error=0.; wrong=0
    try:
        for part in range(3):
            tok=all_ids[part*P:(part+1)*P]; buffered=[]; acts=[]; logs=[]; prompt=None; mismatches=[]
            for k,batch in enumerate(tok.split(16)):
                cache={}; lp=net.forward(batch,cache)
                assert len(got)==1; hidden=got.pop()
                assert hidden.dtype==double and hidden.shape[-1]==D
                if k==0:
                    err=(lp-readout(net,batch,hidden)).abs().max(); max_error=max(max_error,err.item())
                    wrong=max(wrong,(lp-readout(net,batch,-hidden)).abs().max().item()); prompt=hidden[0,0].clone()
                if part==2: logs.append(lp[:,1:].contiguous())
                assert torch.allclose(hidden[:,0],prompt.expand_as(hidden[:,0]),atol=1e-12,rtol=0)
                buffered.append(hidden[:,1:].flatten(0,1).float())
                acts.append(torch.hstack([cache[f'layers.{i}.mlp'][:,1:].reshape(-1,D) for i in range(2)]).float())
                # Causal replay of every generation draw (on true prefix) using the stock generator stream.
                logits=lp[:,:-1]/.85; logits[...,1]=-torch.inf
                for q,pp in enumerate(logits.softmax(-1)):
                    seed=70000001+part*P+k*16+q
                    stream=rng(seed)
                    sampled=torch.cat([torch.multinomial(p,1,generator=stream) for p in pp])
                    if not torch.equal(sampled,batch[q,1:]): mismatches.append((seed,(sampled!=batch[q,1:]).nonzero().ravel().tolist()))
            splits.append(SimpleNamespace(x=torch.cat(buffered),re=torch.cat(acts),ids=tok[:,1:].flatten(),prev=tok[:,:-1].flatten(),rows=tok,h=all_h[part*N:(part+1)*N],lp=logs,prompt=prompt))
            say('Stock causal draws', 'ABT'[part], 'poems',P,'states',N,'mismatches',len(mismatches),mismatches[:3])
            assert not mismatches
    finally:
        del net._scores
    assert max_error<1.e-10 and wrong>.1
    say(f'1920 unique poems, stock sample replay all {3*N} draws. Readout max abs Δlogp={max_error:.3g} inverted control={wrong:.3g}')
    return (*splits,desc.double())

def pursue(x,basis):
    # Stage 1 project the residual recursively; stage 2 refit on a distinct support.
    assert torch.allclose(basis.norm(dim=1),torch.ones(len(basis)),atol=1e-6)
    overlap=basis@basis.T; z=x.new_zeros(len(x),M)
    for a in range(0,len(x),1024):
        sl=slice(a,a+1024); orig=x[sl]@basis.T
        score=orig; support=[]; vals=[]
        for step in range(K):
            height,col=score.max(dim=-1); height=height.relu()
            support.append(col); vals.append(height)
            if step+1<K:
                score=torch.addcmul(score,overlap.index_select(0,col),height[:,None],value=-1.)
                score[torch.arange(len(col)),col]=-torch.inf
        ix=torch.stack(support,dim=1); amp=torch.stack(vals,dim=1)
        diag=overlap.diag()[ix]; b=orig.gather(1,ix)
        restrict=overlap[ix.unsqueeze(2),ix.unsqueeze(1)]
        for col in list(range(K))*2:
            derivative=(restrict[:,:,col]*amp).sum(dim=-1)-b[:,col]
            amp[:,col]=(amp[:,col]-derivative/diag[:,col]).relu()
        z[sl].scatter_(1,ix,amp)
    assert z.isfinite().all() and not (z<0).any() and (z.count_nonzero(dim=1)<=K).all()
    return z

def direct_check(x,d,z):
    # No Gram matrices or recurrences: subtract each selected contribution in vector space.
    sample=torch.arange(0,len(z),37); input=x[sample].double(); d=d.double(); resid=input.clone(); ix=[]
    for j in range(K):
        scores=resid@d.T
        if ix: scores.scatter_(1,torch.stack(ix,1),-torch.inf)
        winner=scores.argmax(1); ix.append(winner)
        resid-=scores.max(1).values.relu()[:,None]*d[winner]
    design=d[torch.stack(ix,1)]; w=z[sample].double().new_zeros(len(sample),K)
    resid=input.clone()
    for j in range(K):
        w[:,j]=(design[:,j]*resid).sum(1).relu(); resid-=w[:,j,None]*design[:,j]
    for j in list(range(K))*2:
        b=design[:,j]; resid+=b*w[:,j,None]
        w[:,j]=((b*resid).sum(1)/b.square().sum(1)).relu(); resid-=w[:,j,None]*b
    pred=z[sample].double()@d; diff=(pred-(input-resid)).abs().amax(1)
    say('Explicit residual check, f64 vs f32, held-out n',len(sample),'max difference',float(diff.max()),'above 1e-4',int((diff>1.e-4).sum()))
    assert (diff>1.e-4).sum()<=len(sample)*.005

def sampled(x,seed): return unit(x[torch.randperm(len(x),generator=rng(seed))[:M]])

def train(s,test,seed):
    m=s.x.double().mean(0).float(); x=s.x-m
    d=sampled(x,seed); initial=d.clone()
    for iteration in range(16):
        a=pursue(x,d)
        # Unconstrained linear term for each block; deleting diagonal removes self.
        H=(a.T@a).double(); G=(a.T@x).double(); assert H.diag().min()>0
        H.fill_diagonal_(0); cur=d.double()
        for j in range(M):
            v=G[j]-H[j]@cur
            assert v.norm()>1.e-8
            cur[j]=v/v.norm()
        d=cur.float()
        if iteration in (0,7,15): say('Independent fit seed',seed,'passes',iteration+1)
    z=pursue(x,d); zt=pursue(test.x-m,d)
    say(f'Final fit {seed} training FVE={1-((x-z@d).double().square().sum()/x.double().square().sum()):.6f} used={int((zt.sum(0)>0).sum())} min/max support={int(zt.count_nonzero(dim=1).min())}/{int(zt.count_nonzero(dim=1).max())}')
    direct_check(test.x-m,d,zt)
    return SimpleNamespace(d=d,init=initial,center=m,z=z,zt=zt)

def reconstruct(net,A,T,F1,F2,boot):
    mu=F1.center; xa=A.x-mu; xt=T.x-mu
    den=(T.x.double()-mu).reshape(P,-1).square().sum(1)
    wss=within(T.x,T.ids).square().sum()
    # Mean of grouped squared errors vs separate centering of reconstruction and target.
    scores={}; losses={}
    def calc(name,y,kl=False):
        res=T.x.double()-y.double(); loss=res.reshape(P,-1).square().sum(1)
        v=float(1-loss.sum()/den.sum()); w=float(1-within(res,T.ids).square().sum()/wss)
        scores[name]=v; losses[name]=loss
        k='-'
        if kl:
            total=0.
            for page,rec,lp in zip(T.rows.split(16),y.double().reshape(P,L,D).split(16),T.lp):
                sub=readout(net,page,torch.cat([T.prompt.expand(len(page),1,D),rec],dim=1))[:,1:]
                total+=float(F.kl_div(sub,lp,log_target=True,reduction='sum'))
            k=f'{total/N:.6f}'
        say(f'R independent {name} FVE={v:.5f} within={w:.5f} KL={k}')
    calc('learned-A',mu+F1.zt@F1.d,True); calc('learned-B',F2.center+F2.zt@F2.d)
    means=table_per_id(A.x.double(),A.ids); count=A.ids.bincount(minlength=V)
    lookup=torch.where(count[:,None]>0,means/count[:,None].clamp(min=1),mu.double())
    calc('currentId',lookup.float()[T.ids],True)
    # Fit least squares directly on centered design, not its normal equations.
    R=A.re.double(); base=R.mean(0); R-=base
    fit=torch.linalg.lstsq(R,xa.double(),driver='gelsd')
    say('Dense trained rank',int(fit.rank))
    calc('dense-AllReLU',mu+(T.re.double()-base)@fit.solution,True)
    del R,fit
    e,U=torch.linalg.eigh((xa.double().T@xa.double())/N)
    pcs=xt.double()@U; which=pcs.abs().topk(K,1).indices
    signed=torch.zeros_like(pcs); signed.scatter_(1,which,pcs.gather(1,which))
    calc('signed-PCA',mu+signed@U.T,True)
    writes=unit(torch.hstack((net.W['layers.0.second'],net.W['layers.1.second'])).T.float())
    desc=unit(net.W['input.meaning'].T.float()); desc=torch.vstack((desc,-desc))
    for name,d in [('ReLU-write',writes),('signed-input-axes',desc)]: calc(name,mu+pursue(xt,d)@d,True)
    r0=pursue(xt,F1.init); ra=pursue(xa,F1.init)
    controls=[]
    for name,number,seed in [('state',8,9450),('iso',4,9470),('cov',4,9480)]:
        for j in range(number):
            key=f'{name}-{j}'; controls.append(key)
            if name=='state':
                d=sampled(xa,seed+j if j else 9401)
            else:
                noise=torch.randn(M,D,generator=rng(seed+j),dtype=double)
                if name=='cov': noise=(noise*e.sqrt())@U.T
                d=unit(noise.float())
            init=(key=='state-0'); z=r0 if init else pursue(xt,d)
            calc(key,mu+z@d,init)
    best=max(controls,key=lambda s:scores[s]); ref='learned-A'; base_ok=(scores[ref]>=.75)
    def fv_reps(name): return 1-losses[name][boot].sum(1)/den[boot].sum(1)
    vals=fv_reps(ref)
    for name in [best,'signed-PCA']:
        gap=scores[ref]-scores[name]; ci=vals-fv_reps(name)
        say(f'R learned-A minus {name} {gap:+.5f}',interval(ci))
        base_ok &= gap>=.05 and float(ci.quantile(.025))>0
    stress=vals-torch.stack([fv_reps(c) for c in controls]).amax(0)
    say('Stress: reselect maximum on each whole-poem resample',interval(stress))
    say('R independent',base_ok)
    return base_ok,ra,r0,scores

def main():
    say('D94-v independent from original stock; 2026-12-25, no D94 artifacts imported.')
    say('Verifier protocol SHA256',digest('PREREG.md'),'addendum',digest('ADDENDUM.md'))
    say('Weights before',digest(weights)); assert digest(weights)==expected
    try: net=load(threads=1)
    except Exception as ex: say('blocked:',repr(ex)); raise
    say('torch',torch.__version__,'nice',os.nice(0),'threads',torch.get_num_threads(),'device',net.embed.device)
    assert net.embed.device.type=='cpu' and torch.get_num_threads()==1
    A,B,T,flags=acquire(net)
    a=train(A,T,9401); b=train(B,T,9402)
    boot=torch.randint(P,(1000,P),generator=rng(9433)); say('Bootstrap 1000 held-out poem resamples 95%')
    r,ra,rt,scores=reconstruct(net,A,T,a,b,boot); T.lp.clear()
    from stats_ext import tagcheck, history, atlas
    t=tagcheck(net,A,T,a,ra,rt,flags,boot)
    c=history(A,B,T,a,b,ra,rt)
    atlas(net,A,T,a,b,flags)
    say('Independent gate decisions R',r,'T',t,'C',c,'sum',sum([r,t,c]),'/3')
    say('Weights after',digest(weights)); assert digest(weights)==expected
if __name__=='__main__':
    try: main()
    except Exception: say('ERROR',traceback.format_exc()); raise
    finally: log.close()
