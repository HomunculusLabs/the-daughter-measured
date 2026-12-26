"""D80-v: independent causal reader. Run by anchor.py, or dpy effects.py after it.
Unroll 2 factorial trees over groups of whole poems, then create a branching
sequence for cue interventions (parallel final tokens, no connections between
them). No worker modules, intermediate probabilities, or state used.
"""
import sys,time,itertools
sys.dont_write_bytecode=True
from anchor import wt,root,sha,expected,load,corpus,variant,Path
import torch

from torch.nn.functional import linear
sys.stdout=open('output.txt','a',buffering=1)
start=time.monotonic()
print('Independent network and intervention runs',sha(__file__))
assert sha(wt)==expected
torch.set_grad_enabled(False); torch.set_default_dtype(torch.float64)
m=load(threads=1); W=m.W
I=m.id; Q=I['月']; F=I['冬']; S=I['歲']
E=m.embed.contiguous(); own=W['input.word'].T.contiguous(); cards=E-own
_,X,path=corpus(m,'on'); X=X[:,:80]; assert sha(path) in (root/'output.txt').read_text()
B=W['bias'][0]; assert W['bias'].eq(B).all()
base=torch.empty(X.shape)
where=X.eq(F)|X.eq(S); poem,t=where.nonzero(as_tuple=True); orig=X[poem,t]
rows=torch.full_like(X,-1); rows[poem,t]=torch.arange(len(t))
print('D30',len(t),'sites',len(poem.unique()),'poems',int(orig.eq(F).sum()),'冬',int(orig.eq(S).sum()),'歲')
D=W['descriptors']; mind=D.min(dim=1).values
def marked(c): return (D[:96,I[c]]>mind[:96]+1e-6).nonzero().flatten().tolist()
print('tags', {c:marked(c) for c in '冬秋歲月'})
assert set(marked('秋'))==set(marked('冬'))|{45}
# Fold the output projections of each head into its values, so that sums
# over keys are in residual coordinates. Form each half-key contraction
# separately, shifting position on the left term rather than on K.
proj={}
for layer,h in itertools.product(range(2),repeat=2):
    pre=f'layers.{layer}.heads.{h}.'
    proj[layer,h]=torch.cat([W[pre+'q']/128**.5,W[pre+'k'],W[pre+'o']@W[pre+'v']])
def norm(z): return z*torch.rsqrt(z.square().mean(-1,keepdim=True)+1e-6)
def mlp(z,l):
    return z+linear(linear(norm(z),W[f'layers.{l}.first']).clamp(min=0),W[f'layers.{l}.second'])
def position(n,nfork):
    # n positions of shared history, nfork independent leaves read at n.
    p=torch.arange(n+nfork).clamp_max(n)
    prev=(p-1).clamp(min=0)
    allow=(p[:,None]>p[None,:]) | torch.eye(len(p),dtype=torch.bool)
    mask=[W['position.'+str(h)][p[:,None],p[None,:]].masked_fill(~allow,-torch.inf) for h in (0,1)]
    return prev,mask
def attend(z,layer,pos,local=None):
    p,pa=pos; state=norm(z); y=z
    for h in range(2):
        q,k,v=linear(state,proj[layer,h]).chunk(3,dim=-1)
        l=q[:,:,:64].bmm(k[:,:,:64].transpose(-1,-2)).index_select(-1,p); l[:,:,0]=0
        r=q[:,:,64:].bmm(k[:,:,64:].transpose(-1,-2))
        a=(l+r+pa[h]).softmax(-1)
        if layer==0 and local:
            i=local['priorA0']; a[:,i,:i]=0 # other leaves are masked already
            a[:,local['localH'+str(h)],:]=0
        y=y+a.bmm(v)
    return y

def moon(z,x,b,j,leaf=0,stress_idx=None):
    # For just the rows queried, contract k into the queries before reading
    # history. Numerator = exp(vocab logit) + pointer weights on 月. No
    # queried token (nor virtual replacement) is itself 月.
    states=norm(z); cur=states[b,j]
    v=linear(cur,m.unembed,B)
    q=linear(cur,W['pointer.q'])/128**.5
    l=q[:,:64]@W['pointer.k'][:64]; r=q[:,64:]@W['pointer.k'][64:]
    if leaf:
        n=x.size(1); batch=x.size(0)
        block=states[:,:n].transpose(1,2)
        def dots(query): return query.reshape(batch,leaf,-1).bmm(block).flatten(0,1)
        left=dots(l); right=dots(r); bias=W['position.2'][n,:n+1]
        s=torch.cat((torch.zeros_like(left[:,:1]),left),1)+torch.cat((right,(r*cur).sum(1,keepdim=True)),1)+bias
        hit=torch.nn.functional.pad(x[b].eq(Q),(0,1),value=False)
    else:
        n=x.size(1); hist=states[b]; left=hist.bmm(l.unsqueeze(-1)).squeeze(-1); right=hist.bmm(r.unsqueeze(-1)).squeeze(-1)
        s=right+W['position.2'][j,:n]; s[:,1:]+=left[:,:-1]; s.masked_fill_(torch.arange(n)[None,:]>j[:,None],-torch.inf)
        hit=x[b].eq(Q)
    # No overflow on the model's scale; checks against direct forward below.
    pv=v.exp(); pc=s.exp(); dv=pv.sum(1); d=dv+pc.sum(1)
    cp=(pc*hit).sum(1)/d
    if stress_idx is not None:
        # Post hoc sensitivity only: do the qualitative statements apply
        # at the actual generation temperature after the unknown mask?
        # First two leaves are actual character substitutions, not hybrids.
        for pos,c in enumerate('冬歲'):
            ys=pv[pos::leaf].clone(); mass=pc[pos::leaf]
            ys.scatter_add_(1,x,mass[:,:-1]); ys[:,I[c]]+=mass[:,-1]
            ys[:,1]=0
            put('sample'+c,stress_idx,ys.pow(1/.85)[:,Q]/ys.pow(1/.85).sum(1))
    return pv[:,Q]/d+cp,pv[:,Q]/dv,cp,cur

allres={}
def put(k,idx,vals):
    if k not in allres: allres[k]=torch.full((len(t),),float('nan'))
    allres[k][idx]=vals

def globalset(ids,N):
    x=X[ids,:N]; local=where[ids,:N]; b,j=local.nonzero(as_tuple=True); idx=rows[ids[b],j]
    base[ids[b],j]=m.forward(x)[b,j,Q].exp()
    pos=position(N,0)
    # tree switch order at leaves = A0,M0,A1,M1,P for network;
    # for no input card, both attention stages are always on.
    for withcard in (True,False):
        x0=(E if withcard else own)[x]
        for a0 in ((0,1) if withcard else (1,)):
            h0=attend(x0,0,pos) if a0 else x0
            for m0 in (0,1):
                x1=mlp(h0,0) if m0 else h0
                for a1 in ((0,1) if withcard else (1,)):
                    h1=attend(x1,1,pos) if a1 else x1
                    for m1 in (0,1):
                        x2=mlp(h1,1) if m1 else h1
                        y,v,cp,cur=moon(x2,x,b,j)
                        if withcard:
                            z=f'N{a0}{m0}{a1}{m1}'
                            put(z+'1',idx,y); put(z+'0',idx,v)
                            if z=='N1111':
                                put('copied',idx,cp)
                                for r in marked('月'):
                                    # change one coordinate at a time, recomputing 月's actual unembedding
                                    off=D[:,Q].clone(); off[r]=mind[r]
                                    diff=m.unembed[Q]-W['output.word'][:,Q]-W['output.meaning']@off
                                    put(f'out{r}',idx,cur@diff)
                        if a0 and a1:
                            z=f'D{int(withcard)}{m0}{m1}'
                            put(z+'1',idx,y); put(z+'0',idx,v)

def check_global():
    # test complete switch grid on stratified examples against ordinary
    # Daughter.forward, using pointer mask -inf rather than undoing mixing.
    s=torch.linspace(0,len(t)-1,15).round().long(); z=X[poem[s]]
    errs=[]
    for k in allres:
        if not k.startswith(('N','D')): continue
        if k[0]=='N': a0,m0,a1,m1,p=map(int,k[1:]); card=1
        else: card,m0,m1,p=map(int,k[1:]); a0=a1=1
        d=variant(m,'intact' if card else 'table')
        for l,(aa,mm) in enumerate([(a0,m0),(a1,m1)]):
            if not aa:
                for h in (0,1): d.W[f'layers.{l}.heads.{h}.v'].zero_()
            if not mm: d.W[f'layers.{l}.first'].zero_()
        if not p: d.W['position.2'].fill_(-torch.inf)
        gold=d.forward(z)[torch.arange(len(s)),t[s],Q].exp()
        errs.append((gold-allres[k][s]).abs().max().item())
    er=(allres['N11111']-base[poem,t]).abs().max().item()
    print('Switch branches checked vs stock',len(errs),'on',len(s),'max',max(errs),'all original sites max',er)
    assert max(errs+[er])<1e-10

def save():
    assert all(torch.isfinite(v).all() for v in allres.values())
    torch.save(dict(allres,poem=poem,pos=t,winter=(orig==F),prev=X[poem,t-1],prev_id={c:I[c] for c in '歲的~'}),'effects.pt')

last=(where*torch.arange(1,81)).max(dim=1).values
order=last.argsort(descending=True); order=order[last[order]>0]
for k,ids in enumerate(order.split(64)):
    globalset(ids,int(last[ids[0]]))
    if k%20==0: print('factorial',k,'elapsed',time.monotonic()-start)
save(); check_global()
for name in ('N11111','D0111','N01111','N10111','N11101','N11110','N00000'):
    print(name,*[f'{100*allres[name][orig==c].mean():.6f}%' for c in (F,S)])
print('Global switches complete',time.monotonic()-start)

def branch(idx,n,ablate):
    x=X[poem[idx],:n]; batch=len(idx); nat=E[orig[idx]]
    clone={'冬':E[F],'歲':E[S]}
    if not ablate:
        clone.update({c:E[I[c]] for c in '秋春夏年'})
        for a,b in ('冬歲','歲冬','冬秋','秋冬'):
            clone[a+b]=cards[I[a]]+own[I[b]]
        for r in marked('冬'):
            new=D[:,F].clone(); new[r]=mind[r]
            clone['in'+str(r)]=W['input.meaning']@new+own[F]
        for k in ('priorA0','localH0','localH1'): clone[k]=nat
    if ablate=='history': clone={'history':nat}
    leaf=len(clone); z=torch.stack([u.expand(batch,-1) for u in clone.values()],1)
    z=torch.cat([(own if ablate=='history' else E)[x],z],dim=1)
    pos=position(n,leaf)
    if ablate!='A0': z=attend(z,0,pos,({k:n+i for i,k in enumerate(clone)} if not ablate else None))
    z=mlp(z,0); z=mlp(attend(z,1,pos),1)
    b=torch.arange(batch).repeat_interleave(leaf); j=torch.arange(n,n+leaf).repeat(batch)
    y,v,_,_=moon(z,x,b,j,leaf,idx if not ablate else None)
    for i,k in enumerate(clone):
        pre='withoutA0' if ablate=='A0' else ''
        put(pre+k,idx,y.reshape(batch,leaf)[:,i])
        if k in ('冬','歲'): put(pre+k+'mute',idx,v.reshape(batch,leaf)[:,i])

def check_branch():
    s=torch.linspace(0,len(t)-1,61).round().long(); z=X[poem[s]].clone(); row=torch.arange(len(s)); errs=[]
    for c in '冬歲秋春夏年':
        z[row,t[s]]=I[c]
        for pre,d in [('',m),('withoutA0',variant(m,'a0'))] if c in '冬歲' else [('',m)]:
            logits=d.forward(z)[row,t[s]]; out=logits[:,Q].exp(); errs.append((out-allres[pre+c][s]).abs().max().item())
            if not pre and c in '冬歲':
                logits[:,1]=-torch.inf
                errs.append(((logits/.85).softmax(-1)[:,Q]-allres['sample'+c][s]).abs().max().item())
    for a,b in ('秋冬','冬秋','冬歲','歲冬'):
        z[row,t[s]]=1; d=variant(m,'intact'); d.embed[1]=cards[I[a]]+own[I[b]]
        out=d.forward(z)[row,t[s],Q].exp(); errs.append((out-allres[a+b][s]).abs().max().item())
    for pre,nm in [('', 'N1111'),('withoutA0','N0111')]:
        for suff,p in [('mute','0'),('','1')]:
            rec=torch.where(orig==F,allres[pre+'冬'+suff],allres[pre+'歲'+suff]); errs.append((rec-allres[nm+p]).abs().max().item())
    print('virtual leaf checks: stock on',len(s),'and natural endpoint identities on',len(t),'max',max(errs)); assert max(errs)<1e-10

for n in sorted(t.unique().tolist(),reverse=True):
    for ids in (t==n).nonzero().flatten().split(96):
        for a in ('','A0','history'): branch(ids,n,a)
    if n%15==0: print('crossed prefixes length',n,'elapsed',time.monotonic()-start)
save(); check_branch()
for k in ('冬','歲','秋','冬秋','秋冬','priorA0','history'):
    print('branch',k,*[f'{100*allres[k][orig==c].mean():.6f}%' for c in (F,S)])
print('independent model runs PASS; weights end',sha(wt),'seconds',time.monotonic()-start); assert sha(wt)==expected
if Path('assess.py').exists():
    import runpy
    runpy.run_path('assess.py',run_name='__main__')
