"""D82. Run from this directory with dpy analyze.py (writes output.txt and local corpora).
Stock cached stepping follows daughter.py and the D19 KV pattern. All edits are transient.
"""
import gzip, hashlib, math, os, sys, time, warnings
from pathlib import Path
from collections import Counter
sys.dont_write_bytecode = True
warnings.filterwarnings('ignore', message='Failed to initialize NumPy')
HERE = Path(__file__).resolve().parent
assert HERE == Path.cwd()
sys.path.insert(0, str(HERE.parent.parent))
from tools.common import load, WDIR, poem
from daughter import rms_norm as norm
import torch
import torch.nn.functional as F

torch.set_grad_enabled(False)
torch.set_default_dtype(torch.float64)
start = time.monotonic()
import io
out = open('output.txt', 'w', encoding='utf8', buffering=1) if __name__=='__main__' else io.StringIO()
def emit(*args):
    print(*args, file=out)
def note(*args):
    emit(*args)
    print('%.2fs'%(time.monotonic()-start), *args, flush=True)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
WEIGHT = Path(WDIR)/'model.safetensors'
SHA = '7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
initial = sha('PREREG.md')
note('D82 | why name | 2026-12-25 ET | EIM-1 | D19 anchors; D17 census; D37 lookup comparison')
emit('PREREG.md start', initial, 'analyze.py',sha(__file__))
emit('weights sha256 before',sha(WEIGHT)); assert sha(WEIGHT)==SHA
m = load(threads=1)
W, V, ID = m.W, m.vocab, m.id
L, N, FIRST, B, TEMP = 80, 4000, 82026001, 2000, .85
SEEDS = list(range(FIRST, FIRST+N))
NV, WIDTH = m.embed.shape
H = WIDTH//2
assert NV==384 and WIDTH==128 and ID['＊']==1 and ID['~']==0
assert torch.get_num_threads()==1 and m.embed.device.type=='cpu' and m.embed.dtype==torch.float64
emit('CPU threads=1 float64 N',N,'seeds',FIRST,'..',SEEDS[-1], 'prompt ~; generated',L, 'mask id 1; T=0.85; 1.0 warm; bootstrap',B,'95% seed 1982')
def sh(i): return V[int(i)].replace('\n','⏎').replace(' ','␣')
D, M, Z = m.encode('的名字')
CU = (D, M); NEXT = {D:M, M:Z}
BIAS = W['bias'][0]
assert (W['bias']==BIAS).all()
counts = (BIAS - BIAS.min()).exp().round().long()-1
assert counts.sum()==57330 and counts[1]==1864
real = counts.sum().item()-counts[1].item()
ref = counts.double()/real*L
C = min(ref[M],ref[Z]).item()
emit('census round(exp(b-min))-1; total',int(counts.sum()), '＊',int(counts[1]), 'denominator',real)
for j in (D,M,Z): emit(f'{sh(j)} count={counts[j]} share={ref[j]/L:.8f} per_poem={ref[j]:.6f}')
emit(f'名字 ceiling C={C:.6f} per 80; actual bigram count unknown')
DESC = W['descriptors']
EI = (W['input.meaning'] @ DESC).T
EO = W['input.word'].T
UI = (W['output.meaning'] @ DESC).T
UO = W['output.word'].T
assert torch.equal(EI+EO,m.embed) and torch.equal(UI+UO,m.unembed)
HEAD = {(l,h):f'layers.{l}.heads.{h}' for l in range(2) for h in range(2)}
HC = {k:f'H{l}{h}' for (l,h),k in HEAD.items()}
CAND = ('inTable','inOwn','H00','H01','H10','H11','F0','F1') # cut named part
FURTHER = ('L0','L1','bothL','allAttn','allMLP','inTags','inSound')
IN_ALT = {'inTable':EO,'inOwn':EI,
          'inTags':EO+(W['input.meaning'][:,96:] @ DESC[96:]).T,
          'inSound':EO+(W['input.meaning'][:,:96] @ DESC[:96]).T}

def samp(p, temp=TEMP):
    q = p.log(); q[...,1]=-torch.inf
    return (q/temp).softmax(-1)

def voc(logits):
    v = logits.clone(); v[...,1]=-torch.inf
    return (v/TEMP).softmax(-1)

def readids(p):
    with gzip.open(p, 'rt',encoding='utf8') as f:
        return torch.tensor([[ID[c] for c in s.rstrip('\n').replace('⏎','\n')] for s in f],dtype=torch.long)

def stats(ids):
    x = ids[:,1:]
    assert x.shape[1]==L and not (x==1).any() and (ids[:,0]==0).all()
    k = {'D':x.eq(D), 'M':x.eq(M), 'Z':x.eq(Z),
         'DM': x[:,:-1].eq(D)&x[:,1:].eq(M), 'MZ':x[:,:-1].eq(M)&x[:,1:].eq(Z),
         'd':x[:,:-2].eq(D), 'dm': x[:,:-2].eq(D)&x[:,1:-1].eq(M),
         'm': x[:,:-1].eq(M)}
    k['DMZ'] = k['dm']&x[:,2:].eq(Z)
    k['other'] = k['MZ'] & ids[:,:-2].ne(D)
    k['WORD'] = k['MZ'].any(1,keepdim=True)
    for prev in '我你': k[prev] = k['DMZ'] & ids[:,:-3].eq(ID[prev])
    s = {a:v.sum(1).double() for a,v in k.items()}
    assert torch.equal(s['DMZ']+s['other'],s['MZ'])
    s['unpairedZ']=s['Z']-s['MZ']; s['unpairedM']=s['M']-s['MZ']
    return s

def report_counts(name,ids):
    s=stats(ids); a={k:v.mean().item() for k,v in s.items()}
    emit(name,'n',len(ids),'raw', ' '.join(f'{k}={int(v.sum())}' for k,v in s.items()))
    emit(name,'ratios', *(f'{sh(i)}={a[k]/ref[i]:.4f}' for k,i in zip('DMZ',(D,M,Z))),
         f"名字/C={a['MZ']/C:.4f} per100={100*a['MZ']:.2f} reach={100*a['WORD']:.2f}%")
    chain=a['d']*(a['dm']/a['d'])*(a['DMZ']/a['dm'])
    assert abs(chain-a['DMZ'])<1e-10
    emit(name, f"名字={a['MZ']:.6f} = 的可用 {a['d']:.6f} x P(名|的) {a['dm']/a['d']:.6f} x P(字|的名) {a['DMZ']/a['dm']:.6f} = {chain:.6f} + other {a['other']:.6f}",
         f"的名字/名字={a['DMZ']/a['MZ']:.5f} P(字|名)={a['MZ']/a['m']:.5f}")
    return s

def anchors():
    note('\nANCHOR: recount archived D19. Ratios vs unigrams, not training pair counts.')
    db={}; base=None
    for arm in ('BASE','OFF','T1','T1-OFF'):
        p=HERE.parent/'20261224-wave3-D19'/f'corpus-{arm}.txt.gz'
        x=readids(p); assert x.shape==(5000,81)
        if arm=='BASE': base=x
        emit(arm,'archive sha256',sha(p))
        st=report_counts('D19 '+arm,x)
        db[arm]=[float(st[k].mean()/ref[i]) for k,i in zip('MZ',(M,Z))]
        if arm=='BASE':
            p=f"{st['MZ'].mean()*100:.1f}"; r=f"{st['WORD'].mean()*100:.1f}"
            assert (p,r)==('72.9','41.8')
            emit('D19 BASE per100',p,'reach',r+'%')
    for arm,want in [('BASE','2.10 2.30'),('OFF','2.12 2.31'),('T1','1.42 1.57')]:
        got=' '.join(f'{i:.2f}' for i in db[arm]); emit('D19',arm,'名 字',got); assert got==want
    assert m.decode(base[0].tolist())==poem(m,30001)
    note('D19 anchors PASS; exact stock seed 30001')
    return base

# Both full-page and incremental readers. The current key has the previous token's
# first half. Refresh only the current key/value for a path cut, never the past.
def empty(b):
    return {k:(torch.zeros(b,L+1,WIDTH),torch.zeros(b,L,WIDTH) if k!='pointer' else None) for k in (*HC,'pointer')}

def select(mem,rows,end):
    return {k:(a[rows,:end],v[rows,:end]) for k,(a,v) in mem.items() if k!='pointer'}

def score(h,key,idx,mem,t,write):
    K=mem[key][0]; a=h @ W[key+'.k'].T
    if write:
        K[:,t,H:]=a[:,H:]; K[:,t+1,:H]=a[:,:H]
        K=K[:,:t+1]; pos=W[f'position.{idx}'][t,:t+1]
    else:
        K[torch.arange(len(h)),t,H:]=a[:,H:]
        pos=W[f'position.{idx}'][t,:K.size(1)]
        pos=pos.masked_fill(torch.arange(K.size(1))[None,:]>t[:,None],-torch.inf)
    return (K @ (h @ W[key+'.q'].T).unsqueeze(-1)).squeeze(-1)/math.sqrt(WIDTH)+pos

def local(tok,mem,t,cut='',write=False,extra=None):
    # t is scalar for KV stepping or a vector of query positions for fixed prefixes.
    x=IN_ALT.get(cut,m.embed)[tok] if extra is None or 'input' not in extra else extra['input']
    for l in (0,1):
        if cut in ('bothL','L'+str(l)): continue
        h=norm(x); add=0
        for i in (0,1):
            n=HEAD[l,i]
            if cut in ('allAttn',HC[n]): continue
            s=score(h,n,i,mem,t,write)
            if extra is not None and extra.get('link')==HC[n]:
                j=t-extra['lag']; ok=(j>=0)&(t>0)
                s[ok,j[ok]]=-torch.inf
            v=mem[n][1]
            if write:
                v[:,t]=h @ W[n+'.v'].T; v=v[:,:t+1]
            else:
                v[torch.arange(len(x)),t]=h @ W[n+'.v'].T
            add=add+(s.softmax(-1)[:,None,:] @ v).squeeze(1) @ W[n+'.o'].T
        x=x+add
        if cut not in ('allMLP','F'+str(l)):
            act=(norm(x) @ W[f'layers.{l}.first'].T).relu()
            if extra is not None and extra.get('mlp')==l: act[:,extra['unit']]=0
            x=x+act @ W[f'layers.{l}.second'].T
    return norm(x)

def page(ids):
    b,t=ids.shape
    x=m.embed[ids]; mem={}; trace={}
    for l in (0,1):
        h=norm(x); add=0
        for i in (0,1):
            n=HEAD[l,i]; k=h @ W[n+'.k'].T; v=h @ W[n+'.v'].T
            K=torch.cat((F.pad(k[:,:-1,:H],(0,0,1,0)),k[:,:,H:]),-1)
            mem[n]=(K,v)
            att=m._scores(h,n,i).softmax(-1)
            trace[HC[n]]=att
            add=add+att @ v @ W[n+'.o'].T
        x=x+add
        act=(norm(x) @ W[f'layers.{l}.first'].T).relu()
        trace['F'+str(l)]=act
        x=x+act @ W[f'layers.{l}.second'].T
    return norm(x),mem,trace

def native(logits,ps,ids):
    both=torch.cat([logits,ps],-1).softmax(-1)
    a=both[:,:NV]; copy=torch.zeros_like(a).scatter_add_(1,ids,both[:,NV:])
    return a+copy,copy,a.sum(-1,keepdim=True)

def clamp_vocab(logit,g,cop):
    # replace the conditional vocabulary member of the *native* mixture.
    return g*logit.softmax(-1)+cop

def step(ids,t,mem,arm='stock',win=None):
    tok=ids[:,t]; z=local(tok,mem,t,write=True)
    logits=z @ m.unembed.T+BIAS
    ps=score(z,'pointer',2,mem,t,True)
    p,cop,g=native(logits,ps,ids[:,:t+1])
    if arm=='off': p=logits.softmax(-1)
    if arm in ('entry','finish'):
        c=D if arm=='entry' else M
        ix=(tok==c).nonzero().flatten()
        if len(ix):
            q=local(tok[ix],select(mem,ix,t+1),torch.full_like(ix,t),win[c])
            p[ix]=clamp_vocab(q @ m.unembed.T+BIAS,g[ix],cop[ix])
    if arm in ('warmD','warmM'):
        temp=torch.full((len(ids),1),TEMP); temp[tok==(D if arm=='warmD' else M)]=1.
    else: temp=1. if arm=='warm' else TEMP
    return samp(p,temp),p,cop

def write(seeds,arm,win):
    ids=torch.zeros(len(seeds),L+1,dtype=torch.long); mem=empty(len(seeds))
    gs=[torch.Generator().manual_seed(s) for s in seeds]
    for t in range(L):
        q,_,_=step(ids,t,mem,arm,win)
        ids[:,t+1]=torch.cat([torch.multinomial(p,1,generator=g) for p,g in zip(q.unbind(),gs)])
    return ids

def generate(arm,win):
    # deterministic compressed files; rerun from seeds rather than trusting a prior cache.
    note('generating',arm, *(win.values() if arm in ('entry','finish') else ()))
    x=torch.cat([write(SEEDS[a:a+200],arm,win) for a in range(0,N,200)])
    fn=f'corpus-{arm}.txt.gz'
    with gzip.GzipFile(fn,'wb',mtime=0) as f:
        for row in x.tolist(): f.write((m.decode(row).replace('\n','⏎')+'\n').encode('utf8'))
    assert torch.equal(x,readids(fn)); emit('saved',fn,sha(fn))
    if arm=='stock':
        for i in (0,N//2,N-1): assert m.decode(x[i].tolist())==poem(m,SEEDS[i])
        emit('3/3 fresh samples exactly match stock generate()')
    return x

# Independent check: direct full-sequence pass with edits only in the final row.
def slow_switch(ids,cut):
    x=m.embed[ids]
    if cut=='inTable': x[:,-1]=W['input.word'].T[ids[:,-1]]
    if cut=='inOwn': x[:,-1]=(W['input.meaning'] @ W['descriptors']).T[ids[:,-1]]
    for l in (0,1):
        h=norm(x); add=0
        for i in (0,1):
            n=HEAD[l,i]
            a=m._scores(h,n,i).softmax(-1) @ (h @ W[n+'.v'].T) @ W[n+'.o'].T
            if cut==HC[n]: a[:,-1]=0
            add=add+a
        x=x+add
        z=(norm(x) @ W[f'layers.{l}.first'].T).relu() @ W[f'layers.{l}.second'].T
        if cut=='F'+str(l): z[:,-1]=0
        x=x+z
    return (norm(x[:,-1]) @ m.unembed.T+BIAS).softmax(-1)

def gates(base):
    x=base[:12,:L]; cache={}; p=m.forward(x,cache).exp()
    mem=empty(len(x)); err=0.
    for t in range(L):
        q,y,cop=step(x,t,mem)
        err=max(err,float((p[:,t]-y).abs().max()))
        if t in (1,15,46,79):
            for cut in CAND:
                z=local(x[:,t],select(mem,torch.arange(len(x)),t+1),torch.full((len(x),),t,dtype=torch.long),cut)
                v=(z@m.unembed.T+BIAS).softmax(-1)
                err=max(err,float((v-slow_switch(x[:,:t+1],cut)).abs().max()))
    assert err < 1e-11
    assert torch.equal(write([30001,30002,30003],'stock',None),base[:3])
    note(f'GATES PASS stock step vs stock forward; all 8 cuts vs slow final-row pass max abs={err:.3g}; archived seed match 3/3')

# Evaluate only *opportunities*, not just sampled hits. For the probability split,
# record the copy mass before the mask or temperature; never subtract it post-power.
def fixed(x,win=None):
    dev=win is None
    note('prefix panel', 'development' if dev else 'fresh',len(x))
    rows={c:[] for c in CU}; maxerr=0.
    for start0 in range(0,len(x),48):
        ids=x[start0:start0+48,:L]
        h,mem,trace=page(ids)
        ps=m._scores(h,'pointer',2)
        for c in CU:
            tgt=NEXT[c]; b,t=(ids==c).nonzero(as_tuple=True)
            if not len(b): continue
            tok=ids[b,t]; z=h[b,t]; hist=select(mem,b,L)
            logit=z @ m.unembed.T+BIAS
            p,cop,g=native(logit,ps[b,t],ids[b]); prob=samp(p); basev=voc(logit)
            result={'poem':b+start0,'time':t,'prev':ids[b,t-1], 'target':x[start0+b,t+1],
                    'seen':((ids[b]==tgt)&(torch.arange(L)[None,:]<=t[:,None])).any(1),
                    'p':prob[:,tgt], 'v':basev[:,tgt], 'warm':samp(p,1.)[:,tgt],
                    'raw':p[:,tgt], 'copy':cop[:,tgt], 'gate':1-g[:,0]}
            def save(tag,log):
                alt=samp(clamp_vocab(log,g,cop))
                result['p_'+tag]=alt[:,tgt]; result['v_'+tag]=voc(log)[:,tgt]
                if not dev and tag==win[c]: result['after']=alt
            restored=local(tok,hist,t)
            maxerr=max(maxerr,(restored-z).abs().max().item(), (samp(clamp_vocab(logit,g,cop))-prob).abs().max().item())
            if start0==0:
                refp=m.forward(ids)[b,t].exp()
                maxerr=max(maxerr,(p-refp).abs().max().item())
            for cut in CAND+(() if dev else FURTHER):
                y=local(tok,hist,t,cut); save(cut,y @ m.unembed.T+BIAS)
                if not dev and cut==win[c]: result['alt']=y
            if not dev:
                result.update({'orig':z,'g':g,'cop':cop,'before':prob})
                save('outTable',z @ UO.T+BIAS); save('outOwn',z @ UI.T+BIAS)
                save('bias',logit-BIAS); save('justBias',BIAS.expand_as(logit))
                for ic,e in [('full',m.embed),('Table',EI),('Own',EO)]:
                    for oc,u in [('full',m.unembed),('Table',UI),('Own',UO)]:
                        r=norm(e[c]) @ u.T + BIAS
                        result['lookup_'+ic+'_'+oc]=voc(r)[tgt].expand(len(t))
                # extra probes are descriptive, not part of winner selection
                if win[c]=='inTable':
                    for j in active(c):
                        e=m.embed[c]+W['input.meaning'][:,j]*(neutral[j]-DESC[j,c])
                        y=local(tok,hist,t,extra={'input':e.expand(len(t),-1)})
                        save('row'+str(j),y @ m.unembed.T+BIAS)
                elif win[c].startswith('H'):
                    for lag in [0,1,2,3]:
                        y=local(tok,hist,t,extra={'link':win[c],'lag':lag})
                        save('lag'+str(lag),y @ m.unembed.T+BIAS)
                        result['attn'+str(lag)]=torch.where(t>=lag,trace[win[c]][b,t,t-lag],0.)
                elif win[c].startswith('F'):
                    result['act']=trace[win[c]][b,t]
            rows[c].append(result)
    assert maxerr<1e-10
    emit(f'prefix match check max abs {maxerr:.3g}')
    return {c:{k:torch.cat([u[k] for u in rr]) for k in rr[0]} for c,rr in rows.items()}

neutral=DESC.mode(1).values
neutral[96:]=DESC[96:].mean(1)
def active(c): return [i for i in range(96) if DESC[i,c]!=neutral[i]]

def screen(panel):
    win={}
    for c,row in panel.items():
        p=row['p'].mean(); losses={k:float(1-row['p_'+k].mean()/p) for k in CAND}
        win[c]=max(losses,key=losses.get)
        emit('screen',sh(c),'n',len(row['p']),'stock',f'{p:.6f}','loss',*(f'{k}={v:.6f}' for k,v in losses.items()))
    note('preselection frozen before fresh generation:',*(f'{sh(c)}→{sh(NEXT[c])}:{k}' for c,k in win.items()))
    return win

# Common bootstrap weights across all fresh arms, preserving poem and seed clusters.
weights=None
def initboot():
    global weights
    idx=torch.randint(N,(B,N),generator=torch.Generator().manual_seed(1982))
    weights=torch.zeros(B,N).scatter_add_(1,idx,torch.ones(B,N))

def boot(a):
    return torch.cat([a.mean().view(1),weights @ a.double()/len(a)])

def pp(a,n=4):
    v=a[0].item(); lo,hi=a[1:].quantile(torch.tensor([.025,.975])).tolist()
    return f'{v:.{n}f} [{lo:.{n}f}, {hi:.{n}f}]'

def lower(a): return float(a[1:].quantile(.025))

def ctrls(r,c):
    # Preserve each alternative's norm and cosine to stock exactly. Random plane
    # shared across examples in each control; masks, copy and gate unchanged.
    orig=r['orig']; alt=r['alt']; beta=(alt*orig).sum(1,keepdim=True)/(orig**2).sum(1,keepdim=True)
    along=orig*beta; radius=(alt-along).norm(dim=1,keepdim=True)
    ctrl=[]; error=0.
    for i in range(64):
        a=torch.randn(WIDTH,generator=torch.Generator().manual_seed(8202+i))
        tot=0.
        for b in range(0,len(orig),1500):
            sl=slice(b,b+1500); z=orig[sl]
            d=a-z*((a*z).sum(1,keepdim=True)/(z*z).sum(1,keepdim=True))
            y=along[sl]+radius[sl]*d/d.norm(dim=1,keepdim=True)
            error=max(error,(y.norm(dim=1)-alt[sl].norm(dim=1)).abs().max().item(), ((y-alt[sl])*z).sum(1).abs().max().item())
            q=samp(clamp_vocab(y @ m.unembed.T+BIAS,r['g'][sl],r['cop'][sl]))
            tot+=float(q[:,NEXT[c]].sum())
        ctrl.append(1-tot/r['p'].sum().item())
    assert error<1e-9
    loss=1-r['p_'+WIN[c]].sum()/r['p'].sum(); a=torch.tensor(ctrl)
    beat=int((a<loss).sum()); avgcos=float(F.cosine_similarity(orig,alt).mean())
    emit(f'{sh(c)} {WIN[c]} mean cosine={avgcos:.6f} equal-angle error={error:.3g} loss={loss:.6f} controls min={a.min():.6f} median={a.quantile(.5):.6f} max={a.max():.6f} beaten={beat}/64')
    emit('controls seed=8202..8265',sh(c),' '.join(f'{v:.5f}' for v in ctrl))
    return beat

def detail(panel):
    both=True; testB=False
    for c,r in panel.items():
        target=NEXT[c]; cut=WIN[c]; label=sh(c)+'→'+sh(target)
        note('\nFRESH PREFIX',label, 'n',len(r['p']), 'selected',cut, 'keys/gate fixed')
        prev=r['prev']; seen=r['seen']; all_=torch.ones_like(seen)
        emit('Each row: native raw target and copy BEFORE mask/temp, fraction of raw target due to copy, gate=all copy. Then actual sampler incl. mask/temp, vocab-only, and altered gate-held sampler.')
        masks={'all':all_,'new':~seen,'repeat':seen,'can_finish':r['time']<79,'after我':prev==ID['我'],'after你':prev==ID['你'],'after的':prev==D,'afterOther':(prev!=ID['我'])&(prev!=ID['你']),'non的':prev!=D}
        for k,v in masks.items():
            if not v.any(): continue
            mean=lambda j:float(r[j][v].mean())
            emit(f"{label} {k:12s} n={int(v.sum())} raw={mean('raw'):.6f} copy={mean('copy'):.6f} fraction={mean('copy')/mean('raw'):.5f} gate={mean('gate'):.5f} p={mean('p'):.6f} vocab={mean('v'):.6f} cut={mean('p_'+cut):.6f} T1={mean('warm'):.6f} observed={float(r['target'][v].eq(target).double().mean()):.6f}")
        emit('Rows name what is REMOVED except justBias. F=MLP, H=attention layer/head; inTable=drop projected descriptors on present input only. p=gate-held; v=no pointer.')
        p0=float(r['p'].mean()); v0=float(r['v'].mean())
        for tag in sorted(k[2:] for k in r if k.startswith('p_')):
            pm=float(r['p_'+tag].mean()); vm=float(r['v_'+tag].mean())
            emit(f'{label} {tag:12s} p={pm:.6f} loss={1-pm/p0:.5f} v={vm:.6f} v_loss={1-vm/v0:.5f} v_keep={vm/v0:.5f}')
        for k in sorted(r):
            if k.startswith(('lookup_','attn')): emit(label,k,'%.6f'%r[k].mean())
        emit(label,'input tag rows off-mode',active(c),'output tag rows off-mode',active(target))
        if cut.startswith('F'):
            l=int(cut[1]); dot=W[f'layers.{l}.second'].T @ m.unembed[target]
            v=r['act'].mean(0)*dot
            emit('exploratory direct mean unnormalized MLP contributions, not mediated effects',[(int(i),round(float(v[i]),4)) for i in v.topk(8).indices])
        pb=r['before'].mean(0); pa=r['after'].mean(0)
        kset=(pb>=.001)&(torch.arange(NV)!=target)
        loss=1-pa[target]/pb[target]; other=1-pa[kset]/pb[kset]
        tv=(r['before']-r['after']).abs().sum(1).mean()/2
        emit(f'{label} all competitors q>=0.001: {int(kset.sum())}, lost as much proportionally: {int((other>=loss).sum())}, average per-step TV={tv:.6f}')
        emit(label,'top followers before->after',*(f'{sh(j)}:{pb[j]:.5f}->{pa[j]:.5f}' for j in pb.topk(14).indices))
        quant=lambda v:boot(torch.zeros(N).scatter_add_(0,r['poem'],v))
        count=quant(torch.ones_like(r['p'])); before=quant(r['p']); after=quant(r['p_'+cut]); drop=1-after/before
        emit(label,'p',pp(before/count,5),'cut',pp(after/count,5),'relative loss',pp(drop,5))
        if c==M:
            v=quant(r['v']); n=quant(r['v_bothL']); comp=(quant(r['v_inOwn'])-quant(r['v_inTable']))/count
            emit('B no layers',pp(n/count,5),'keep',pp(n/v,5),'own-cut minus table-cut',pp(comp,5))
            testB=bool((n/count)[0]>=.5 and (n/v)[0]>=.7 and comp[0]>0)
        b=ctrls(r,c)
        both=both and drop[0].item()>=.30 and b>=61
    return testB,both

def flow(x):
    s=stats(x); u={k:boot(v) for k,v in s.items()}
    emit('stock shares of pairs:',*(f'{k}={pp(u[k]/u["MZ"])}' for k in ('DMZ','我','你','other')))
    emit('stock 我+你 的名字 share of pairs',pp((u['我']+u['你'])/u['MZ']))
    emit('stock pair share among 名',pp(u['MZ']/u['M']),'among 字',pp(u['MZ']/u['Z']))
    emit('stock 的→名 share among 名',pp(u['DM']/u['M']),'per-poem 名 NOT after 的',pp(u['M']-u['DM']))
    emit('A compare 的名字',pp(u['DMZ'],6),'to C',f'{C:.6f}','ratio',pp(u['DMZ']/C))
    for j in ('名','名字','的名字','字'):
        cc=Counter()
        for ids in x.tolist():
            a=m.decode(ids).replace('\n','⏎').replace(' ','␣')
            for i in range(1,len(a)):
                if a.startswith(j,i): cc[a[max(0,i-2):i]]+=1
        emit('stock top left contexts of',j,cc.most_common(12))
    return bool((u['DMZ']/u['MZ'])[0]>=.60 and lower(u['DMZ'])>C)

def audit(x,y,arm):
    diff=x.ne(y); ix=diff.any(1); first=diff[ix].long().argmax(1)
    if arm in ('warmD','entry','warmM','finish'):
        c=D if arm in ('warmD','entry') else M
        assert (x[ix,first-1]==c).all()
        tally=Counter((sh(a),sh(b)) for a,b in zip(x[ix,first].tolist(),y[ix,first].tolist()))
        emit(arm,'first split',int(ix.sum()),'all after',sh(c),'top',tally.most_common(6))
    else: emit(arm,'first split',int(ix.sum()))

def verdict(raw,ta,tb,tc0):
    note('\nFREE WRITING, paired seed bootstrap; counts per 80 unless noted.')
    db={name:{k:boot(v) for k,v in s.items()} for name,s in raw.items()}
    base=db['stock']; drops={}
    for name,r in db.items():
        emit(name,'名字',pp(r['MZ'],5),'per100',pp(100*r['MZ'],2),'reach%',pp(100*r['WORD'],2),'ratio/C',pp(r['MZ']/C))
        emit(name,'mean',*(k+' '+pp(r[k],5) for k in ('D','M','Z','DM','DMZ','other','unpairedM','unpairedZ')))
        emit(name,'census ratio',*(sh(i)+' '+pp(r[k]/ref[i]) for k,i in zip('DMZ',(D,M,Z))))
        if name=='stock': continue
        drops[name]={k:1-r[k]/base[k] for k in ('MZ','M','Z','D','DMZ','other')}
        emit(name,'paired relative loss',*(k+' '+pp(v) for k,v in drops[name].items()))
        emit(name,'absolute drop 名字',pp(base['MZ']-r['MZ'],5),'excess over C retained',pp((r['MZ']-C)/(base['MZ']-C)), 'excess removed',pp((base['MZ']-r['MZ'])/(base['MZ']-C)))
    e,f=drops['entry'],drops['finish']
    tc=bool(tc0 and all(z['MZ'][0]>=.25 and lower(z['MZ'])>0 and z['Z'][0]>=.15 for z in (e,f)) and e['M'][0]>=.15 and abs(f['M'][0])<.15)
    delta=base['MZ']-db['warm']['MZ']; de=base['MZ']-db['warmD']['MZ']; df=base['MZ']-db['warmM']['MZ']
    kept=(db['off']['MZ']-C)/(base['MZ']-C)
    emit('D global cooling gain',pp(delta,5),'warmD share',pp(de/delta),'warmM share',pp(df/delta),'difference in losses',pp(de-df,5),'off keeps',pp(kept))
    td=bool(delta[0]>0 and (de/delta)[0]>=.25 and lower(de-df)>0 and kept[0]>=.75)
    emit('D global cooling gain as fraction of cold excess over C',pp(delta/(base['MZ']-C)))
    for k in ['D','M','Z']: emit('D global cooling gain as fraction of cold excess over unigram census',k,pp((base[k]-db['warm'][k])/(base[k]-ref[{'D':D,'M':M,'Z':Z}[k]])))
    count=sum([ta,tb,tc,td]); decision='SUPPORTED' if count==4 else 'PARTIALLY SUPPORTED' if count else 'REFUTED'
    note('D82',decision,f'{count}/4',f'A={ta} B={tb} Cfixed={tc0} C={tc} D={td}')

if __name__=='__main__':
    archive=anchors(); gates(archive)
    WIN=screen(fixed(archive[:2000]))
    initboot()
    fresh=generate('stock',WIN)
    raw={'stock':report_counts('stock',fresh)}
    ta=flow(fresh)
    tb,tc0=detail(fixed(fresh,WIN))
    for name in ('entry','finish','off','warm','warmD','warmM'):
        y=generate(name,WIN); audit(fresh,y,name); raw[name]=report_counts(name,y)
    verdict(raw,ta,tb,tc0)
    ritual=poem(m,20261225)
    Path('poem.txt').write_text(ritual+'\n',encoding='utf8')
    emit('poem.txt stock seed 20261225',repr(ritual))
    emit('weights sha256 after',sha(WEIGHT)); assert sha(WEIGHT)==SHA
    emit('PREREG.md end',sha('PREREG.md')); assert sha('PREREG.md')==initial
    note('PASS: all arithmetic checks, archive anchors, first splits, hashes. No edits persisted.')
