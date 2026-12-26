"""D72: token circuits, local counterfactual replay and four preregistered tests.
Run from this directory: dispatcher/dpy analyze.py
No new weights; diagnostics are next-token reads on fixed pages. See PREREG.md.
"""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import csv, gzip, json, time
from collections import defaultdict
from types import SimpleNamespace as NS
import torch
import torch.nn.functional as F
from anchor_pages import ROOT, digest, weights, pages, load, poem
from daughter import rms_norm as norm

torch.set_grad_enabled(False)
torch.set_default_dtype(torch.float64)
assert Path.cwd()==ROOT
T0=time.monotonic()
print('D72 L0H0 atlas | 20261225-burn-D72 | anchor D34/D44 | D30 comparison | D42 A/B')
print('start weights sha256',weights(),'PREREG.md',digest('PREREG.md'),flush=True)
m=load(threads=1)
W=m.W; U=m.unembed; E=m.embed; V,D=E.shape
assert V==384 and D==128 and torch.get_num_threads()==1
print(f'CPU threads={torch.get_num_threads()} | vocab={V} width={D} half={D//2} | {E.dtype}')
H=norm(E); scale=D**-0.5
I=m.id; til,per,lf,me,you,love=m.encode('~。\n我你愛')
lex=torch.tensor([c not in '~。，？！\n ＊' for c in m.vocab]); excl=m.encode('我你妳君吾汝她他')
allowed=lex.clone(); allowed[excl]=False
ch=lambda i:m.vocab[int(i)].replace('\n','⏎').replace(' ','␠')
n0='layers.0.heads.0'; n1='layers.0.heads.1'
N=2048; BATCH=32; NB=1000; g=torch.Generator().manual_seed(72025)

def note(*args): print('[%.2fs]'%(time.monotonic()-T0),*args,flush=True)
def close(tag,err):
    print(f'gate {tag} max|error|={float(err):.3e}',flush=True)
    assert err<1e-9,tag

def enc(data):
    x=torch.tensor([m.encode(t) for t in data]); assert x.size(1)==81 and (x[:,0]==0).all() and not (x==1).any()
    return x[:,:80].contiguous()

def archived(which):
    name,start,hsh={'A':('on',4200001,'154232d091c2854b7593f9ccd25a50697f6f8bb456199fb370aa526641117bdd'),
                    'B':('fresh-on',4210001,'437cbda1681e232f5fa0d821a31b2f8f32033a4dd01fe5c0ff0367357f6294e6')}[which]
    path=ROOT.parent/'20261224-wave5-D42'/f'poems-{name}.jsonl.gz'
    assert digest(path)==hsh
    with gzip.open(path,'rt') as f: texts=[json.loads(next(f)) for _ in range(N)]
    assert all(texts[j]==poem(m,start+j) for j in [0,N-1])
    note(f'D42 {which} {path.name} sha256={hsh} seeds={start}..{start+N-1} {N} poems, endpoints match 2/2, ~, 80 draws, 0.85')
    return enc(texts)

def tables(n):
    q,k,v=[H@W[n+'.'+c].T for c in 'qkv']; d=D//2
    a=q[:,:d]@k[:,:d].T*scale; b=q[:,d:]@k[:,d:].T*scale
    z=v@W[n+'.o'].T
    return NS(a=a,b=b,z=z,L=z@U.T,q=q,k=k)
C,C1=tables(n0),tables(n1)

def forward0(ids,c,i):
    T=ids.shape[1]; cur=ids[:,:,None]
    a=F.pad(c.a[cur,ids[:,None,:-1]],(1,0)); b=c.b[cur,ids[:,None,:]]
    s=a+b+W[f'position.{i}'][:T,:T]
    s.masked_fill_(torch.ones(T,T,dtype=torch.bool).triu(1),-torch.inf)
    p=s.softmax(-1)
    return NS(a=a,b=b,s=s,p=p,w=p@c.z[ids])

def score_loc(r,h,n,i):
    # Re-use earlier *stock* keys. At the diagonal j=t, k_first is still stock, k_last is new.
    q=h@W[n+'.q'].T; k=h@W[n+'.k'].T
    half=D//2
    old=r.ptr if n=='pointer' else r.l1
    k0=old@W[n+'.k'].T
    shifted=torch.cat([F.pad(k0[:,:-1,:half],(0,0,1,0)),k0[:,:,half:]],-1)
    s=q@shifted.transpose(1,2)*scale+W[f'position.{i}'][:r.T,:r.T]
    s.diagonal(dim1=1,dim2=2).add_((q[:,:,half:]*(k-k0)[:,:,half:]).sum(-1)*scale)
    return s.masked_fill_(r.upper,-torch.inf)

def full_or_local(r,pre,local,paths=False):
    # local=True is a stack of separate interventions; no patched row sees another.
    def mlp(x,i):return (norm(x)@W[f'layers.{i}.first'].T).relu()@W[f'layers.{i}.second'].T
    ml0=mlp(pre,0); x=pre+ml0; h=norm(x)
    if not local: r.l1=h
    heads=[]
    for i in range(2):
        name=f'layers.1.heads.{i}'
        if local:
            a=score_loc(r,h,name,i).softmax(-1)
            old=r.l1@W[name+'.v'].T
            v=a@old+a.diagonal(dim1=1,dim2=2).unsqueeze(-1)*(h@W[name+'.v'].T-old)
        else:
            a=m._scores(h,name,i).softmax(-1); v=a@(h@W[name+'.v'].T)
        heads.append(v@W[name+'.o'].T)
    x=x+(heads[0]+heads[1]); ml1=mlp(x,1); x=x+ml1
    h=norm(x)
    if not local:r.ptr=h
    logits=h@U.T+W['bias'][:r.T]
    scores=score_loc(r,h,'pointer',2) if local else m._scores(h,'pointer',2)
    both=torch.cat((logits,scores),-1).softmax(-1)
    p=both[:,:,:V].scatter_add(-1,r.ids[:,None,:].expand(-1,r.T,-1),both[:,:,V:])
    res=NS(p=p,v=logits.softmax(-1),logits=logits,copy=both[:,:,V:].sum(-1))
    if paths:
        res.paths=[pre,ml0,*heads,ml1]; res.div=(x.square().mean(-1)+1e-6).sqrt()
    return res

def full(ids,paths=False):
    t=ids.shape[1]; p=forward0(ids,C,0); q=forward0(ids,C1,1)
    r=NS(ids=ids,T=t,a=p,b=q,pre=E[ids]+p.w+q.w,upper=torch.ones(t,t,dtype=torch.bool).triu(1))
    r.out=full_or_local(r,r.pre,False,paths)
    return r

def replay(r,delta,paths=False):return full_or_local(r,r.pre+delta,True,paths)

def glob(r,delta):
    # Don't overwrite replay caches.
    return full_or_local(NS(T=r.T,ids=r.ids),r.pre+delta,False)

def diag(a):return a.diagonal(dim1=1,dim2=2)
def back(a):return F.pad(a.diagonal(offset=-1,dim1=1,dim2=2),(1,0))
def at(a,j):return a.gather(-1,j[...,None]).squeeze(-1)
def mass(s,z):return s[...,None]*z

def tags(ids):
    b,t=ids.shape; pos=torch.arange(t).expand(b,t)
    x=ids; prev=F.pad(x[:,:-1],(1,0),value=1); word=lex[x]
    start=torch.where(x==til,pos,0).cummax(-1).values
    age=pos-start-1; young=(x==per)&(age>=1)&(age<=5)
    later=start>0; exact=young&later&(prev.gather(1,start)==per)
    offset=pos-torch.where(~word,pos,0).cummax(-1).values
    return NS(x=x,prev=prev,word=word,start=start,pos=pos,age=age,later=later,young=young,exact=exact,offset=offset)

def cutdelta(r,z):
    s=r.a.s.clone(); s.scatter_(-1,z.start[...,None],-torch.inf)
    # Restore rows which are not period queries before softmax, esp. t=0.
    s=torch.where((z.x==per)[...,None],s,r.a.s)
    return s.softmax(-1)@C.z[z.x]-r.a.w

def part(r,j=0):
    a,c=(r.a,C) if j==0 else (r.b,C1)
    self_=mass(diag(a.p),c.z[r.ids]); one=mass(back(a.p),c.z[F.pad(r.ids[:,:-1],(1,0))])
    return self_,one,a.w-self_-one

def icheck():
    # Full model rescore via exact stock forward for stock and in-memory whole-O zero.
    txt=pages(m); assert len(txt)==200 and txt[0]==poem(m,1) and txt[-1]==poem(m,200)
    print('D44 anchor_pages.json stock direct 1..200',digest('anchor_pages.json'))
    ids=enc(txt); batch=ids[:9]
    r=full(batch); cache={}; lp=m.forward(batch,cache)
    close('weights-only attention',max((cache[n]-a.p).abs().max() for n,a in [(n0,r.a),(n1,r.b)]))
    close('stock forward', (lp.exp()-r.out.p).abs().max())
    close('stock vs sham local', (lp.exp()-replay(r,torch.zeros_like(r.pre)).p).abs().max())
    clone=load(threads=1);clone.W[n0+'.o']=torch.zeros_like(clone.W[n0+'.o'])
    close('global zero vs stock with zero O in memory',(clone.forward(batch).exp()-glob(r,-r.a.w).p).abs().max())
    b=torch.arange(len(batch)); j=torch.tensor([0,1,3,12,21,39,49,65,79]); mask=torch.zeros_like(batch,dtype=torch.bool);mask[b,j]=True
    errs=[]
    for delta in [-r.a.w,-part(r)[0],-part(r)[1],-part(r)[2],cutdelta(r,tags(batch)),C.z[batch]]:
        own=replay(r,delta); ref=glob(r,mass(mask,delta))
        for key in ['p','v','logits','copy']:
            errs.append((getattr(own,key)[mask]-getattr(ref,key)[mask]).abs().max())
    close('single-row interventions vs isolated complete reruns',max(errs))
    stats=torch.zeros(10)
    for x in ids.split(BATCH):
        r=full(x);z=tags(x);pm=x==per; y=z.young&z.later
        p0=r.out.p[:,:,til]; p1=glob(r,-r.a.w).p[:,:,til];p2=glob(r,cutdelta(r,z)).p[:,:,til]
        stats+=torch.tensor([pm.sum(),p0[pm].sum(),p1[pm].sum(),p2[pm].sum(),z.exact.sum(),at(r.a.p,z.start)[z.exact].sum(),y.sum(),p0[y].sum(),p1[y].sum(),p2[y].sum()])
    n,s,a,b,k,att,ny,sy,ay,by=stats.tolist(); anc=[100*(a-s)/n,100*(b-s)/n,100*att/k]
    print(f'D44 forced t=0..79 n={n:g} P(~|。)={100*s/n:.2f}% global zero {anc[0]:+.2f} pp global link cut {anc[1]:+.2f} pp; 。~ young n={k:g} attention {anc[2]:.2f}%')
    print(f'D44 young later n={ny:g} stock={100*sy/ny:.2f}% global zero {100*(ay-sy)/ny:+.2f} pp global cut {100*(by-sy)/ny:+.2f} pp')
    assert n==2846 and all(abs(x-y)<.02 for x,y in zip(anc,[8.04,4.18,70.35]))
    note('ANCHORS PASS')

def rank(v,i):return int((v>v[i]).sum())+1

def top(v,n=5,rev=False):
    return ' '.join(f'{ch(i)}:{v[i]:+.3f}' for i in v.argsort(descending=not rev)[:n])

def statics():
    print('Exact circuits A=previous half, B=content half of K; both include 1/sqrt(128). L=Z @ unembed.T, NO final RMS or downstream.')
    print('word ids',int(lex.sum()),'position.0 t=79 offsets 0..10',*[f'{v:.4f}' for v in W['position.0'][79,69:80].flip(0)])
    for name,M in [('A',C.a),('B',C.b),('Z',C.z),('L',C.L)]:
        x=M-M.mean(0); x=x-x.mean(1,keepdim=True) if name!='Z' else x
        s=torch.linalg.svdvals(x).square();e=s.cumsum(0)/s.sum()
        print(f'{name} centered top1={e[0]:.4f} top5={e[4]:.4f} r90={int((e<.9).sum())+1} PR={float(s.sum().square()/s.square().sum()):.3f}')
        left,_,right=torch.linalg.svd(x,full_matrices=False)
        print(name,'PC1 ± row',top(left[:,0]),'/',top(left[:,0],rev=True))
        if name!='Z': print(name,'PC1 ± col',top(right[0]),'/',top(right[0],rev=True))
        if name!='Z':
            xx=M[lex][:,lex];d=xx.diag()-xx.mean(-1)
            print(f'{name} word diagonal minus row mean n={len(d)} mean={d.mean():+.4f} median={d.median():+.4f} fraction<0={(d<0).double().mean():.4f}')
    print('Lens margins are raw, not probability effects:')
    for t in '~。\n，我你愛的月是兒名字聽見':
        i=I[t];print(f'{ch(i)} A↑ {top(C.a[i],4)} | B↑ {top(C.b[i],4)} | L↑ {top(C.L[i],4)} | L↓ {top(C.L[i],4,True)}')
    print('D34 sign A,B against period query | ranks among all 384, no conditioning on frequency')
    for c in '。~\n？！ ，愛你我月':
        j=I[c];print(f'。→{ch(j)} A={C.a[per,j]:+.5f} rank={rank(C.a[per],j)} B={C.b[per,j]:+.5f} rank={rank(C.b[per],j)} L(j→~ minus LF)={C.L[j,til]-C.L[j,lf]:+.5f} |Z|={C.z[j].norm():.5f}')
    print(f'。→(。~) A+B={C.a[per,per]+C.b[per,til]:+.5f} A rank={rank(C.a[per],per)}/384 B rank={rank(C.b[per],til)}/384; B(~)-B(。)={C.b[per,til]-C.b[per,per]:+.5f}')
    print(f'raw L difference-in-differences (我−你)→(你−我)={(C.L[me,you]-C.L[me,me]-C.L[you,you]+C.L[you,me]):+.5f}')

def bootweights(n):
    idx=torch.randint(n,(NB,n),generator=g)
    return torch.zeros(NB,n).scatter_add_(1,idx,torch.ones(NB,n))

def summary(values,den,bw):
    # ratio of pooled sums, bootstrap whole pages, zero-count pages retained
    est=values.sum()/den.sum();rep=(bw@values)/(bw@den)
    a,b=torch.quantile(rep,torch.tensor([.025,.975]))
    return float(est),float(a),float(b)

def show(triple,k=3):return f'{triple[0]:+.{k}f} [{triple[1]:+.{k}f},{triple[2]:+.{k}f}]'

def paths(stock,edit,mask,i,j):
    # Exact change to logits(i)-logits(j). Scale all write deltas by stock final divisor;
    # charge the divisor change acting on edited state to RMS. Bias cancels.
    direction=U[i]-U[j]
    rows=[((b[mask]-a[mask])@direction)/stock.div[mask] for a,b in zip(stock.paths,edit.paths)]
    rows.append((sum(t[mask] for t in edit.paths)@direction)*(1/edit.div[mask]-1/stock.div[mask]))
    diff=edit.logits[mask]-stock.logits[mask];d=diff[:,i]-diff[:,j]
    if len(d):assert (sum(rows)-d).abs().max()<1e-9
    return torch.stack(rows+[d],-1)

def pathfmt(s):return ' '.join(f'{k}={v:+.4f}' for k,v in zip(['pre','MLP0','L1H0','L1H1','MLP1','RMS','total'],s))

def wordmean(x,c=C):
    counts=x[lex[x]].bincount(minlength=V).double()
    return counts@c.z/counts.sum()

def normword(v):
    # Zeros outside word outputs. v is floor, not mixed with pointer.
    u=v*lex
    return u/u.sum(-1,keepdim=True)

def search_setup(z):
    pair=z.prev*V+z.x
    counts=pair.flatten().bincount(minlength=V*V)
    keys=(counts>=100).nonzero().flatten()
    keys=keys[allowed[keys//V]&allowed[keys%V]]
    idx=torch.full((V*V,),-1);idx[keys]=torch.arange(len(keys))
    sums=torch.zeros((len(keys),V))
    print('A: H4 prefiltered keys with count>=100, no excluded persons/marks:',len(keys))
    return NS(keys=keys,idx=idx,sums=sums,n=counts[keys])

def pick(pool):
    delta=pool.sums/pool.n[:,None];d=delta.abs()
    d[:,~allowed]=0; row=torch.arange(len(pool.keys));d[row,pool.keys//V]=0;d[row,pool.keys%V]=0
    out=d.argmax(-1); order=d.max(-1).values.argsort(descending=True)
    print('H4 A top pairs by strongest eligible |ΔP| for previous OV deletion (pp floor); one output each')
    for k in order[:10]:
        f,j=divmod(int(pool.keys[k]),V);c=int(out[k]);print(f'{ch(f)}{ch(j)}→{ch(c)} A n={int(pool.n[k])} {100*delta[k,c]:+.4f} pp')
    k=int(order[0]);i,j=divmod(int(pool.keys[k]),V);c=int(out[k])
    hit=(i,j,c,float(delta[k,c]))
    print('FROZEN WINNER before B',m.decode([i,j,c]),hit,flush=True)
    return hit

def collect_A(ids):
    # Summaries per query retained for stratification and cluster inference.
    z=tags(ids);pool=search_setup(z);avg=wordmean(ids);d=defaultdict(list)
    wrong=ids.clone()
    for row,mask in zip(wrong,z.word):
        row[mask]=row[mask].roll(-1)
    for start in range(0,len(ids),BATCH):
        x=ids[start:start+BATCH]; r=full(x);t=tags(x);out=r.out; a=r.a.p
        def save(k,v):d[k].append(v.clone())
        def att(name,p):
            save(name+'.self',diag(p));save(name+'.one',back(p));save(name+'.mark',(p*(~t.word[:,None,:])).sum(-1))
        att('stock',a);att('pos',W['position.0'][:r.T,:r.T].masked_fill(r.upper,-torch.inf).softmax(-1).expand(len(x),-1,-1))
        att('noA',(r.a.s-r.a.a).softmax(-1));att('noB',(r.a.s-r.a.b).softmax(-1))
        save('1repeat',at(out.p,x));save('baseline',out.p[:,:,per]);save('baseline_v',out.v[:,:,per]);save('basecopy',out.copy)
        sw=normword(out.v);ctrl=wrong[start:start+len(x)]
        def measure(label,delta):
            e=replay(r,delta);ew=normword(e.v)
            save(label+'.dper',e.p[:,:,per]-out.p[:,:,per]);save(label+'.dper_v',e.v[:,:,per]-out.v[:,:,per]);save(label+'.drep',at(e.p,x)-at(out.p,x))
            save(label+'.tv',.5*(e.p-out.p).abs().sum(-1));save(label+'.tvw',.5*(ew-sw).abs().sum(-1))
            save(label+'.lg',at(ew,x).clamp_min(1e-100).log()-at(sw,x).clamp_min(1e-100).log())
            save(label+'.ctrl',at(ew,ctrl).clamp_min(1e-100).log()-at(sw,ctrl).clamp_min(1e-100).log())
            save(label+'.copy',e.copy-out.copy)
            if label=='prev':
                pos=pool.idx[t.prev*V+x];valid=pos>=0
                pool.sums.index_add_(0,pos[valid],(e.v-out.v)[valid])
            if label in ['prev','all','self']:
                save(label+'.dme',e.v[:,:,me]-out.v[:,:,me]);save(label+'.dyou',e.v[:,:,you]-out.v[:,:,you])
        self_,prev,far=part(r)
        measure('all',-r.a.w);measure('self',-self_);measure('prev',-prev);measure('far',-far)
        measure('mean',mass(back(a),avg-C.z[t.prev]));measure('h1self',-part(r,1)[0]);measure('h1prev',-part(r,1)[1])
        measure('noA',(r.a.s-r.a.a).softmax(-1)@C.z[x]-r.a.w);measure('noB',(r.a.s-r.a.b).softmax(-1)@C.z[x]-r.a.w)
        measure('pos',W['position.0'][:r.T,:r.T].masked_fill(r.upper,-torch.inf).softmax(-1)@C.z[x]-r.a.w)
        if (start+BATCH)%512==0:note('A pages',start+BATCH)
    d={k:torch.cat(v) for k,v in d.items()}
    return d,pick(pool)

def atlastsv(z,d):
    names=['stock.self','stock.one','stock.mark','pos.self','pos.one','noA.self','noA.one','noB.self','noB.one','baseline','1repeat','all.dper','all.tv','all.tvw','self.tvw','prev.tvw','far.tvw','self.drep','prev.drep']
    mask=z.pos>0;counts=z.x[mask].bincount(minlength=V); mv=[]
    for k in names:
        v=d[k][mask];mv.append(torch.zeros(V).scatter_add_(0,z.x[mask],v)/counts.clamp_min(1))
    with open('atlas.tsv','w',encoding='utf8',newline='') as f:
        w=csv.writer(f,delimiter='\t',lineterminator='\n'); w.writerow(['id','char','n_A_t>0','A_diag','B_diag','rawL_diag','A_top','B_top','rawL_high','rawL_low']+names)
        for i in range(V):
            w.writerow([i,ch(i),int(counts[i])]+[f'{M[i,i]:.6f}' for M in [C.a,C.b,C.L]]+[top(C.a[i]),top(C.b[i]),top(C.L[i]),top(C.L[i],5,True)]+[f'{v[i]:.6f}' if counts[i] else 'NA' for v in mv])
    print(f'atlas.tsv {V} rows: A_t>0 N={int(counts.sum())}; observed={int((counts>0).sum())}; {.5:g}*L1 TV. sha256={digest("atlas.tsv")}')

def reportA(ids,d):
    z=tags(ids);atlastsv(z,d);bw=bootweights(len(ids))
    def ci(mask,v):return summary((v*mask).sum(-1),mask.sum(-1).double(),bw)
    def groups():
        yield 'all(t>0)',z.pos>0
        yield 'word',z.word
        yield 'word@1',z.offset==1
        yield 'word@2',z.offset==2
        yield 'word@3+',z.offset>=3
        yield 'after。',z.word&(z.prev==per)
        yield 'after~',z.word&(z.prev==til)
        yield 'after，',z.word&(z.prev==I['，'])
        yield 'afterLF',z.word&(z.prev==lf)
        yield 'word←word',z.word&lex[z.prev]
        for c in '。~\n，我你愛的年月兒是名字聽見':yield ch(I[c]),(ids==I[c])&(z.pos>0)
    print('A QUERY atlas t>0 (arrow here means predecessor). mass self one older, mark-source (any offset), position-only self one, Δ P(。) pp all/self/one/older, full TV all; TV among words only all/self/one/older (floor conditioned).')
    for tag,mask in groups():
        def av(k):return d[k][mask].mean().item()
        self_,one=av('stock.self'),av('stock.one')
        print(f'{tag:<11} n={int(mask.sum()):6} mass {self_:.4f} {one:.4f} {1-self_-one:.4f} marks {av("stock.mark"):.4f} pos {av("pos.self"):.4f} {av("pos.one"):.4f} dP。',*[f'{100*av(k+".dper"):+.3f}' for k in ['all','self','prev','far']],f'TV {av("all.tv"):.4f} TVw',*[f'{av(k+".tvw"):.4f}' for k in ['all','self','prev','far']])
    print('A routing contrast on word queries: self one mark; TV, TVw, Δcopy pp under rerouting vs stock')
    for tag in ['stock','noA','noB','pos']:
        print(tag,*[f'{d[tag+"."+k][z.word].mean():.5f}' for k in ['self','one','mark']],*[f'{d[tag+"."+k][z.word].mean()*fac:+.5f}' for k,fac in [('tv',1),('tvw',1),('copy',100)] if tag!='stock'])
    op=z.word&((z.prev==per)|(z.prev==til));w=z.word
    print('H1 protect first word. Full P(。) and paired Δ in pp on deleting one contribution at t, not edge cut. Mean = replace preceding value by word mean.')
    for name,q in [('primary',op),('。',w&(z.prev==per)),('~',w&(z.prev==til)),('prompt',w&(z.pos==1)),('internal~',w&(z.prev==til)&(z.pos>1)),('3+',z.offset>=3)]:
        print(f'H1 {name} n={int(q.sum())} stock={100*d["baseline"][q].mean():.3f}% no-prev={100*(d["baseline"]+d["prev.dper"])[q].mean():.3f}% floor={100*d["baseline_v"][q].mean():.3f}% no-prev floor={100*(d["baseline_v"]+d["prev.dper_v"])[q].mean():.3f}%')
        print('  dpp',*[k+' '+show(ci(q,100*d[k+'.dper'])) for k in ['prev','self','mean','all','h1prev']])
    a=ci(op,100*d['prev.dper']);b=ci(op,100*(d['prev.dper']-d['self.dper']));c=ci(op,100*d['mean.dper'])
    h1=a[0]>=3 and b[0]>=2 and min(a[1],b[1],c[1])>0
    print('H1 previous - self Δpp',show(b),'bars 3 pp, 2 pp, positive lower bounds:',h1)
    print(f'H2 A n={int(w.sum())} raw exact repeat baseline={100*d["1repeat"][w].mean():.4f}% | log lift on repeat vs rotated within-word control, floor conditioned on words; raw ΔP(repeat) pp')
    for n in ['self','prev','all','h1self','far']:
        p=ci(w,d[n+'.lg']);q=ci(w,d[n+'.ctrl']);v=ci(w,d[n+'.lg']-d[n+'.ctrl']);dp=ci(w,100*d[n+'.drep'])
        print(n,'repeat',show(p,4),'control',show(q,4),'net nats',show(v,4),'raw dpp',show(dp,4))
        if n=='self':h2=p[0]>0 and v[0]>=.25 and v[1]>0
    print('H2 0.25 nat net + positive absolute lift:',h2)
    return h1,h2

def sign_read(ids):
    # Keep one specific opening edge except where explicitly cut; isolate its score and value.
    data=defaultdict(list);pathdata=defaultdict(list)
    for x in ids.split(BATCH):
        r=full(x,True);z=tags(x); s=r.a.s;j=z.start;mask=x==per; att=at(r.a.p,j)
        def add(name,e,aj):
            data[name].append(torch.stack([aj,e.p[:,:,til],e.v[:,:,til],e.p[:,:,lf],e.copy],-1)[mask])
            if hasattr(e,'paths') and name!='stock':pathdata[name].append(paths(r.out,e,z.exact,til,lf))
        add('stock',r.out,att)
        for k,val in [('cut',-torch.inf),('erase-A',-at(r.a.a,j)),('erase-B',-at(r.a.b,j)),('erase-both',-at(r.a.a+r.a.b,j)),('key-to-。',C.b[x,per]-C.b[x,til]),('key-to-LF',C.b[x,lf]-C.b[x,til])]:
            ds=torch.where(mask,val,0.);new=s.scatter_add(2,j[...,None],ds[...,None]).softmax(-1)
            add(k,replay(r,new@C.z[x]-r.a.w,True),at(new,j))
        for k,delta in [('V-to-。',mass(att,C.z[per]-C.z[til])),('V-to-LF',mass(att,C.z[lf]-C.z[til])),('V-zero',-mass(att,C.z[til])),('local-off',-r.a.w)]:
            add(k,replay(r,delta,True),att)
        add('global-off',glob(r,-r.a.w),att);add('global-cut',glob(r,cutdelta(r,z)),torch.zeros_like(att))
    data={k:torch.cat(v) for k,v in data.items()};z=tags(ids);pm=ids==per
    print('A D34/D44. All attention and probabilities in %. erase-A or B means setting just the edge term to zero; V and local-off leave original routing for measurement. floor=pointer off.')
    for name,mask in [('young-after-。~',z.exact),('first-young',z.young&~z.later),('age6+',z.age>=6),('all',pm)]:
        ii=mask[pm];print(f'{name} n={int(ii.sum())} : attention P(~) floor(~) P(LF) copy ΔP(~)pp ΔP(LF)pp')
        s=data['stock'][ii].mean(0)*100
        for key,val in data.items():
            if name!='young-after-。~' and key not in ['stock','local-off','global-off','cut','global-cut','erase-A','V-to-。']:continue
            means=val[ii].mean(0)*100
            print(f' {key:<12}',*[f'{v:.3f}' for v in means],f'{means[1]-s[1]:+.3f} {means[3]-s[3]:+.3f}')
    print('A exact logit margin ~−LF, edit minus stock, young-after-。~; pre=changed L0H0 write divided by stock final RMS, RMS=remaining denominator term.')
    for k,v in pathdata.items():print(k,pathfmt(torch.cat(v).mean(0)))

def blind(r,idx,mode):
    # Computes interventions in parallel for every final query with t-1 = 我 or 你.
    head,c=(r.a,C) if idx==0 else (r.b,C1)
    x=r.ids;z=tags(x);prev=z.prev; on=(prev==me)|(prev==you)
    s=head.s.clone()
    if 'K' in mode or 'A' in mode:
        ds=.5*(c.a[x,me]+c.a[x,you])-c.a[x,prev]
        diag(s).add_(ds*on)
    if 'K' in mode or 'B' in mode:
        ds=.5*(c.b[x,me]+c.b[x,you])-c.b[x,prev]
        s.diagonal(offset=-1,dim1=1,dim2=2).add_((ds*on)[:,1:])
    a=s.softmax(-1);delta=a@c.z[x]-head.w
    if 'V' in mode:delta+=mass(back(a)*on,.5*(c.z[me]+c.z[you])-c.z[prev])
    return delta,a

def h3(B):
    n=512;bw=bootweights(n); ones=torch.ones(n)
    print('H3 paired 512 B stems 24 tokens + 我/你 + query. G logits 你−我 after 我 minus after 你; blind subject at query only. p=floor/full P(你) in 我/你 order, percentages.')
    for verb in '愛疼想給月':
        i=I[verb]; res=defaultdict(list); decomp=defaultdict(list)
        for stems in B[:n,:24].split(BATCH):
            x=torch.cat((stems.repeat_interleave(2,dim=0),torch.tensor([[me,i],[you,i]]).repeat(len(stems),1)),dim=-1)
            r=full(x,True); sel=torch.zeros_like(x,dtype=torch.bool);sel[:,-1]=True
            def add(key,o,a):
                marg=o.logits[:,-1,you]-o.logits[:,-1,me]
                y=torch.stack((marg,100*o.v[:,-1,you],100*o.p[:,-1,you],a[:,-1,-2],a[:,-1,-1]),-1)
                res[key].append(y.reshape(len(stems),2,-1))
                if key!='stock':
                    # edit−stock, so the change after 你 minus the change after 我 is loss of G.
                    p=paths(r.out,o,sel,you,me).reshape(len(stems),2,-1);decomp[key].append(p[:,1]-p[:,0])
            add('stock',r.out,r.a.p)
            for idx,mode in [(0,'KV'),(0,'V'),(0,'K'),(0,'A'),(0,'B'),(1,'KV')]:
                delta,att=blind(r,idx,mode);add(f'H{idx}'+mode,replay(r,delta,True),att)
                if mode=='KV':
                    write=((r.b if idx else r.a).w+delta)[:,-1]
                    assert (write[::2]-write[1::2]).abs().max()<1e-9
        res={k:torch.cat(v) for k,v in res.items()};gaps={k:v[:,0,0]-v[:,1,0] for k,v in res.items()};gg=gaps['stock']
        print(f'  {verb} B(q,我)={C.b[i,me]:+.4f} B(q,你)={C.b[i,you]:+.4f} A(q,我)={C.a[i,me]:+.4f} A(q,你)={C.a[i,you]:+.4f}')
        for k,v in res.items():
            if verb!='愛' and k not in ['stock','H0KV','H0V','H1KV']:continue
            p=v.mean(0);loss=summary(gg-gaps[k],ones,bw)
            print(f'{verb} {k:6s} G={gaps[k].mean():+.4f} lost={show(loss,4)} share={loss[0]/gg.mean():+.4f} p={p[0,1]:.3f}/{p[1,1]:.3f} full={p[0,2]:.3f}/{p[1,2]:.3f} attn_one={p[0,3]:.4f}/{p[1,3]:.4f} attn_self={p[0,4]:.4f}/{p[1,4]:.4f}')
        if verb=='愛':
            for k,v in decomp.items(): print('愛 loss',k,pathfmt(torch.cat(v).mean(0)))
            l=summary(gg-gaps['H0KV'],ones,bw); lv=summary(gg-gaps['H0V'],ones,bw)
            print(f'愛 paired G={show(summary(gg,ones,bw),4)} H0KV lost fraction={show(summary(gg-gaps["H0KV"],gg,bw),4)} V/KV={lv[0]/l[0]:+.4f}')
            verdict=bool(gg.mean()>1 and l[0]>=.25*gg.mean() and l[1]>0 and lv[0]>=.5*l[0])
    print('H3 G>1, lost ≥25%, positive lower bound, V ≥ half loss:',verdict)
    return verdict

def natural(B,winner):
    # Confirm frozen A winner; also find natural 我愛 / 你愛 sites (descriptive).
    i,j,k,deltaA=winner; z=tags(B); hit=(z.prev==i)&(z.x==j); subj=((z.prev==me)|(z.prev==you))&(z.x==love)
    selected=(hit|subj).any(1); test=B[selected];av=wordmean(B);data=defaultdict(list);pth=defaultdict(list); ns=defaultdict(list)
    for x in test.split(BATCH):
        r=full(x,True); t=tags(x);mask=(t.prev==i)&(x==j);pr=part(r)[1];a=back(r.a.p)
        def save(label,o):
            vals=[o.v[:,:,k],o.p[:,:,k],normword(o.v)[:,:,k]]
            data[label].append(torch.stack([((v*mask).sum(-1)) for v in vals],-1))
            if label!='stock':pth[label].append(paths(r.out,o,mask,k,per))
        save('stock',r.out)
        for name,delta in [('prev',-pr),('mean',mass(a,av-C.z[t.prev])),('self',-part(r)[0]),('all',-r.a.w),('h1prev',-part(r,1)[1])]:save(name,replay(r,delta,True))
        for name,o in [('stock',r.out),('H0KV',replay(r,blind(r,0,'KV')[0])),('H0V',replay(r,blind(r,0,'V')[0]))]:
            for who in (me,you):
                where=(x==love)&(t.prev==who)
                ns[name,who].append(torch.stack([o.v[:,:,you][where],o.p[:,:,you][where],(o.logits[:,:,you]-o.logits[:,:,me])[where]],-1))
        data['att'].append((a*mask).sum(-1))
    for label in ('stock','H0KV','H0V'):
        pair=[]
        for who in (me,you):
            v=torch.cat(ns[label,who]);p,q,margin=v.mean(0);pair.append(margin)
            print(f'B natural {label} {ch(who)}愛 n={len(v)} P(你) floor={100*p:.3f}% full={100*q:.3f}% margin={margin:+.4f}')
        print(f'B natural (unmatched) {label} G={pair[0]-pair[1]:+.4f}')
    d={k_:torch.cat(v) for k_,v in data.items()};den=hit.sum(-1).double();bw=bootweights(len(B)); y0=d['stock']
    def ci(y):
        values=torch.zeros(len(B));values[selected]=y
        return summary(values,den,bw)
    print(f'H4 B {ch(i)}{ch(j)}→{ch(k)} n={int(hit.sum())} poems={int(hit.any(1).sum())} mean one-back={show(ci(d["att"]),4)}; floor/full/conditioned P % and Δpp')
    for name,y in d.items():
        if name=='att':continue
        c=[ci(100*(y[:,a]-y0[:,a])) for a in range(3)]
        print(name,*[f'{100*v/den.sum():.4f}%' for v in y.sum(0)],'|',*[show(v,4) for v in c])
        if name=='prev':a0=c[0]
        if name=='mean':a1=c[0]
    for name,v in pth.items():print(f'H4 B change {ch(k)} minus 。',name,pathfmt(torch.cat(v).mean(0)))
    assert den.sum()>0
    passed=bool(den.sum()>=50 and abs(a0[0])>=2 and all(x*deltaA>0 for x in a0+a1))
    print('H4 n>=50 same direction >=2 pp and both intervals support sign:',passed)
    return passed

def main():
    icheck();statics(); A=archived('A')
    print(f'95% percentile cluster bootstrap, {NB} draws seed=72025 | pp=percentage points | t=0..79')
    d,winner=collect_A(A); h1,h2=reportA(A,d); del d
    note('opening-edge contrasts'); sign_read(A)
    B=archived('B');a3=h3(B);a4=natural(B,winner)
    tests=[h1,h2,a3,a4];p=sum(tests);verdict='SUPPORTED' if p==4 else ('REFUTED' if not p else 'PARTIALLY SUPPORTED')
    print(f'D72 verdict {verdict} {p}/4 H1,H2,H3,H4={tests}')
    ritual=poem(m,20261225);Path('poem.txt').write_text(ritual+'\n');print('ritual poem seed=20261225',repr(ritual))
    print('analyze.py sha256',digest('analyze.py'));print('end weights sha256',weights(),'PREREG.md',digest('PREREG.md'))
    note('DONE')

if __name__=='__main__':
    with open('output.txt','w',encoding='utf8',buffering=1) as f:
        # Repeat immutable setup lines here because initialization precedes redirect.
        sys.stdout=f
        print('D72 L0H0 atlas | 20261225-burn-D72 | anchor D34/D44 | D30 comparison | D42 A/B')
        print('pre-analysis weights sha256',weights(),'PREREG.md',digest('PREREG.md'))
        print(f'CPU threads={torch.get_num_threads()} | vocab={V} width={D} half={D//2} | {E.dtype}')
        main()
        sys.stdout=sys.__stdout__
