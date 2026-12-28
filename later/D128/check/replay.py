"""D128-v: full independent inference by packing a branching causal tree.
Run via dpy from the verifier run directory. Outputs replay.txt, no weight edits.
"""
import sys, os
sys.dont_write_bytecode = True
from pathlib import Path
root = Path.cwd()
assert root==Path(__file__).resolve().parent and root.name.endswith('D128-v')
os.environ['TMPDIR']=str(root)
import hashlib, gzip, json, math, time
start=time.monotonic()
try:
    import numpy as np
except ModuleNotFoundError:
    sys.path.append('~/.cache/uv/archive-v0/7TJG-v8aCu3xJpYh')
    import numpy as np
    sys.path.pop()
sys.path.insert(0,str(root.parent.parent))
from tools.common import load, WDIR
import torch as T
T.set_num_threads(1)
T.set_grad_enabled(False)
log=(root/'replay.txt').open('w',buffering=1)
def say(*a):
    print(*a,file=log); print(*a,flush=True)
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
original=root.parent/'20261227-burn-D128'
archive=root.parent/'20261225-xmas-D68/stock-poems.jsonl.gz'
weight=Path(WDIR)/'model.safetensors'
sha='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
assert digest(weight)==sha and digest(archive)=='d59ff59b572d26a1887a93e00a1ede413eadd02bd00d51e83c6b2273b9541ed4'
say('D128-v independent replay | own prereg', digest(root/'PREREG.md'), 'code',digest(Path(__file__)))
say('start weights', digest(weight), 'archive D68',digest(archive))
model=load(threads=1)
W=model.W
assert T.get_num_threads()==1 and model.embed.dtype==T.float64 and model.embed.device.type=='cpu'
say('CPU threads=1 float64', 'numpy',np.__version__, 'torch',T.__version__)
marks='~的。一'; cues='冬歲'; moon=model.id['月']; assert model.id['＊']==1
edits=['intact','V','K','E','Eeq','Vh0','Vh1','Vmean','Vswap','KV']
reads=['raw','mute','write','writeMute']
ends=[a+z for a in marks for z in cues]
# The first layer operates on a common stem and four siblings, each with two cues.
# Each cue fans into ten parallel leaf versions for the remaining layer. No sibling
# can see another; delayed keys follow actual parent edges, not storage offsets.
def layout(stemlen,nver):
    u=stemlen; n=u+4+8*nver
    ids=T.arange(n)
    mark_nodes=T.arange(u,u+4)
    which=mark_nodes.repeat_interleave(nver*2)
    parent=T.cat([(T.arange(u)-1).clamp_min(0),T.full((4,),u-1),which])
    depth=ids.clamp_max(u+1); depth[mark_nodes]=u
    # root has no parent contribution
    ok=(ids[None,:]<u)&(ids[None,:]<=ids[:,None])
    ok.fill_diagonal_(True); ok[ids[u+4:],which]=True
    assert T.equal(ok.sum(1),depth+1)
    def pos(i): return W['position.'+str(i)][depth[:,None],depth[None,:]].masked_fill(~ok,-T.inf)
    return parent,which,pos

def norm(y): return y*T.rsqrt(1e-6+(y*y).mean(-1,keepdim=True))
def linear(x,n): return T.nn.functional.linear(x,W[n])
def mlp(y,l):
    n='layers.'+str(l)
    return y+linear(T.relu(linear(norm(y),n+'.first')),n+'.second')

def projected(x,name,parent,prior,leaf=False):
    k=linear(x,name+'.k')
    k1,k2=k.chunk(2,-1)
    delay=k1[:,parent].clone(); delay[:,0]=0
    st=x.shape[1]-80 if leaf else 0
    q=linear(x[:,st:],name+'.q')/math.sqrt(x.shape[-1])
    q1,q2=q.chunk(2,-1)
    cur=T.bmm(q2,k2.transpose(1,2))+prior[st:]
    return cur+T.bmm(q1,delay.transpose(1,2)), cur

def read(p):
    # probabilities after combining equal labels, then ignore ＊ and power-normalize
    hot=p.pow(1/.85); hot[...,1]=0
    return p[...,moon],hot[...,moon]/hot.sum(-1)

def stock(page):
    cache={}; full=model.forward(page,cache)[:,-1].exp()
    f=full.clone().scatter_add_(1,page,-cache['copy'][:,-1]); f.clamp_min_(0)
    a,c=read(full); b,d=read(f/f.sum(-1,keepdim=True))
    return T.stack([a,b,c,d],1)

def tree(stems):
    B,U=stems.shape; mark=T.arange(U,U+4); leaf=T.arange(U+4,U+12)
    parent,which,prior=layout(U,1)
    extras=T.tensor(model.encode(marks+cues*4)).expand(B,-1)
    symbols=T.cat((stems,extras),1); base=model.embed[symbols]; h=norm(base)
    batch=T.arange(B)[:,None]; row=T.arange(8)[None,:]
    def per(d,at): return d[batch,row,at]
    heads=[]; cost=T.zeros((B,U),dtype=h.dtype)
    for i in range(2):
        n=f'layers.0.heads.{i}'
        s,now=projected(h,n,parent,prior(i))
        a=s.softmax(-1); s[:,leaf,leaf]=now[:,leaf,leaf]
        v=linear(h,n+'.v'); ov=linear(v,n+'.o')
        # Directly construct weighted per-head messages for each candidate and its target.
        pre=a[:,leaf,which,None]*ov[:,which]
        other=a[:,leaf[:4],:U,None]*ov[:,None,:U]
        cost+=(other.norm(dim=-1)-pre[:,:4].norm(dim=-1,keepdim=True)).square().sum(1)
        heads.append((n,a[:,leaf],s[:,leaf].softmax(-1),v,ov,pre,linear(a[:,:U+4]@v,n+'.o')))
    j=T.argmin(cost,1)
    V=T.stack([p[5] for p in heads]).sum(0)
    E=sum(per(p[1],j[:,None])[:,:,None]*p[4][batch,j[:,None]] for p in heads)
    diagnostics=T.stack([V.norm(dim=-1),E.norm(dim=-1),*(p[1][:,T.arange(8),which] for p in heads)],-1)
    ratio=T.where(diagnostics[...,1]!=0,diagnostics[...,0]/diagnostics[...,1],1.)
    # Edit coefficients *after softmax*. Redirect prev weight onto two sibling
    # values for Vmean or onto a different sibling for Vswap. Never change ancestors.
    changed=[]
    for i,(n,a,k,v,ov,pre,ancestor) in enumerate(heads):
        routed=a.unsqueeze(2).repeat(1,1,len(edits),1)
        routed[:,:,2]=k; routed[:,:,9]=k
        for index in [1,5+i,7,8,9]: routed[:,T.arange(8),index,which]=0
        routed[batch,row,3,j[:,None]]=0
        routed[batch,row,4,j[:,None]]*=1-ratio
        wt=a[:,T.arange(8),which]
        routed[:,:,7,U:U+2]+=wt[:,:,None]/2
        swap=mark[T.tensor([1,0,2,3])].repeat_interleave(2)
        routed[:,T.arange(8),8,swap]+=wt
        changed.append(linear(T.bmm(routed.flatten(1,2),v),n+'.o'))
    x0=T.cat([base[:,:U+4]+heads[0][-1]+heads[1][-1],base[:,leaf].repeat_interleave(len(edits),1)+sum(changed)],1)
    h1=mlp(x0,0); n1=norm(h1)
    parent,which,prior=layout(U,len(edits)); x1=h1
    for i in range(2):
        n=f'layers.1.heads.{i}'
        s,_=projected(n1,n,parent,prior(i)); a=s.softmax(-1)
        x1=x1+linear(a@linear(n1,n+'.v'),n+'.o')
    final=norm(mlp(x1,1)); copy_logits,_=projected(final,'pointer',parent,prior(2),True)
    logits=final[:,-80:]@model.unembed.T+W['bias'][U+1]
    # Assemble raw probs from unnormalized masses, adding copies by actual ID.
    vocab=logits.exp(); ptr=copy_logits.exp()
    treeids=T.cat([symbols[:,:U+4],symbols[:,leaf].repeat_interleave(len(edits),1)],1)
    combined=vocab.scatter_add(2,treeids.unsqueeze(1).expand(-1,80,-1),ptr)
    on,hot=read(combined/combined.sum(-1,keepdim=True)); off,hm=read(vocab/vocab.sum(-1,keepdim=True))
    prob=T.stack([on,off,hot,hm],2).reshape(B,8,10,4)
    assert T.isfinite(prob).all() and (prob[:,4:,0]-prob[:,4:,8]).abs().max()<1e-11
    return prob.reshape(B,4,2,10,4),j,diagnostics.reshape(B,4,2,4)

# Build cohorts from text with no reliance on D128 site arrays.
def cohorts():
    old=set()
    for study in ('D30','D37'):
        for f in sorted((root.parent/('20261224-wave4-'+study)).glob('corpus-*.txt.gz')):
            with gzip.open(f,'rt',encoding='utf-8') as inp:
                prev=inp.read().rstrip('\n').split('\n')
            assert all(len(t)==81 for t in prev)
            old.update(prev)
            say('exclusion',study, f.name,len(prev),digest(f))
    pages=[]; broad={p:[] for p in marks[:2]}; exc=[]; natural=[]; core=[]
    with gzip.open(archive,'rt',encoding='utf-8') as inp:
        for i,ln in enumerate(inp):
            obj=json.loads(ln); text=obj['text']; seed=obj['seed']; pages.append(text)
            assert seed==68000001+i and obj['label']=='stock (original weights)' and len(text)==81 and text[0]=='~' and '＊' not in text
            if text.replace('\n','⏎') in old:
                exc.append(seed); continue
            for k in range(1,len(text)-2):
                if text[k] in broad: broad[text[k]].append((i,k+1))
                if text[k] in marks and text[k+1] in cues:
                    natural.append((i,k+1))
                    if text[k] in broad: core.append((i,k+1))
    assert len(pages)==40000 and len(exc)==3
    say('D68 stock',len(pages),'seeds 68000001..68040000 lengths 81; excluded full-text overlaps D30/D37',len(exc),exc)
    # Include additional held-out checks beyond the source's first/middle/last.
    checks=[0,128,802,14896,20000,31001,39999]
    for i in checks: assert pages[i]==model.generate('~',80,temperature=.85,seed=68000001+i)
    say('regenerated stock bare ~ + 80 @0.85:',len(checks),'matched',checks)
    ritual=model.generate('~',80,temperature=.85,seed=20261227)+'\n'
    assert ritual==(original/'poem.txt').read_text()
    say('ritual seed 20261227 exact',digest(original/'poem.txt'))
    grab=np.random.default_rng(1282026); selected=set()
    for a in marks[:2]:
        choices=grab.choice(len(broad[a]),2048,replace=False)
        selected.update(broad[a][j] for j in choices)
        say('origin',a,'eligible',len(broad[a]),'chosen',len(choices))
    core=set(core); union=sorted(selected|core)
    for label,subset in [('broad',selected),('natural_all',natural),('natural_core',core),('overlap',core&selected),('union',union)]:
        say(label,'sites',len(subset),'poems',len({i for i,t in subset}),'distinct stems',len({pages[i][:t-1] for i,t in subset}))
    ids=T.tensor([[model.id[ch] for ch in s] for s in pages])
    return ids,np.array(natural),np.array(union),np.array([x in selected for x in union]),np.array([x in core for x in union])

def parts(keys,size):
    for t in sorted(set(keys[:,1])):
        sel=np.where(keys[:,1]==t)[0]
        for i in range(0,len(sel),size):
            idx=sel[i:i+size]; yield idx,keys[idx,0],int(t)

if __name__=='__main__':
    ids,natural,union,broad,core=cohorts()
    maxima=np.zeros(4); ncheck=0
    for t in (2,5,17,41,79):
        stem=ids[[t,t+21],:t-1]
        exact=stock(T.cat([stem.repeat_interleave(8,0),T.tensor([model.encode(x) for x in ends]*2)],1))
        tri=tree(stem)[0][:,:,:,0].reshape(-1,4)
        maxima=np.maximum(maxima,(exact-tri).abs().amax(0).numpy()); ncheck+=len(exact)
    say('packed-tree intact vs stock 月; same diverse test endings',ncheck,'max errors by readout',maxima.tolist())
    assert maxima.max()<1e-9
    # All arrays below originate from recomputation, not source results.
    pred=np.empty((len(union),4,2,10,4)); diag=np.empty((len(union),4,2,4)); best=np.empty(len(union),dtype='int64')
    done=0
    for idx,poems,t in parts(union,32):
        y,j,d=tree(ids[poems,:t-1]); pred[idx]=y.numpy();best[idx]=j.numpy();diag[idx]=d.numpy()
        if done//2000!=(done+len(idx))//2000: say('progress',done+len(idx),'of',len(union),'seconds',round(time.monotonic()-start,2))
        done+=len(idx)
    assert done==len(union) and (best<union[:,1]-1).all() and (best>=0).all()
    say('packed tree complete',done,'sites',pred.size,'probabilities')
    facts=np.empty((len(natural),4))
    for idx,poems,t in parts(natural,64): facts[idx]=stock(ids[poems,:t+1]).numpy()
    u,t=union.T; f,ft=natural.T; pages=ids.numpy()
    data={'marks':list(marks),'cues':list(cues),'cuts':edits,'reads':reads,'diagnostic_labels':['normV','normE','a0prev','a1prev'],
          'seed':u+68000001,'t':t,'broad':broad,'selected':core,'original_cue':pages[u,t],'original_prev':pages[u,t-1],
          'natural_seed':f+68000001,'natural_t':ft,'natural_prev':pages[f,ft-1],'natural_cue':pages[f,ft],
          'natural_next_moon':pages[f,ft+1]==moon,'j':best,'probabilities':pred,'diagnostics':diag,'natural_probs':facts}
    path=original/'sites.npz'; say('D128 artifact',digest(path))
    with np.load(path,allow_pickle=False) as orig:
        assert sorted(orig.files)==sorted(data)
        for name,expected in data.items():
            a=orig[name]; b=np.asarray(expected);assert a.shape==b.shape and a.dtype.kind==b.dtype.kind
            if a.dtype.kind=='f':
                err=np.max(abs(a-b)); say('independent',name,a.shape,'max abs',err);assert err<1e-9
            else:
                assert np.array_equal(a,b), name
                say('exact',name, a.shape, (b.tolist() if b.size<=10 else 'OK'))
        main=np.isin(data['natural_prev'],model.encode(marks[:2]))
        assert np.array_equal(natural[main],union[core])
        cf=core.nonzero()[0]; i=(data['original_prev'][cf]==model.id['的']).astype(int); k=(data['original_cue'][cf]==model.id['歲']).astype(int)
        referr=np.max(abs(facts[main]-orig['probabilities'][cf,i,k,0]))
        myerr=np.max(abs(facts[main]-pred[cf,i,k,0]))
        say('natural core vs direct stock n=',len(cf),'D128 max_abs=%.3g'%referr,'own %.3g'%myerr)
        assert max(referr,myerr)<1e-9
        say('independent validation PASS, all',len(data),'arrays. Bounds, archiving, earlier matching and controls checked.')
    # Temporary verifier data for the independent summary phase only.
    np.savez('recomputed.npz',**data,vocab=np.asarray(model.vocab))
    say('end weights',digest(weight),'elapsed',round(time.monotonic()-start,2))
    assert digest(weight)==sha
    say('REPLAY PASS')
