"""D188. Run as dispatcher/dpy analyze.py
from this directory. CPU-only, no training. All score counterfactuals precede softmax.
"""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
from copy import copy
from contextlib import redirect_stdout
from collections import defaultdict
from types import SimpleNamespace as Box
import hashlib, gzip, json, math, time, traceback
HERE = Path(__file__).resolve().parent
assert Path.cwd() == HERE
sys.path.insert(0, str(HERE.parents[1]))
import torch
import torch.nn.functional as F
from tools.common import load, WDIR, poem
from daughter import rms_norm as rms

torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
torch.set_grad_enabled(False)
CLOCK = time.monotonic()
CHECK = defaultdict(float)
PIN = '7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
FILES = [Path(WDIR)/'model.safetensors',Path(WDIR)/'config.json',Path(WDIR).parents[1]/'daughter.py',HERE/'PREREG.md',HERE/'analyze.py']
ARCHIVES = [('on',2048,'154232d091c2854b7593f9ccd25a50697f6f8bb456199fb370aa526641117bdd'),
            ('fresh-on',1024,'437cbda1681e232f5fa0d821a31b2f8f32033a4dd01fe5c0ff0367357f6294e6')]
N,T,V,H,SEED,NB,BS = 1024,80,384,128,1882712000,2000,188027
D=H//2
BASE,PAST,CURR,BOTH = ARMS = ((0,0),(1,0),(0,1),(1,1))
TAGS=('LF','~','我','ordinary')
# Probability channels (last dimension). Redirect is computed explicitly, not by deletion of slots.
TOT,VOC,CP,RED,UNI,AFTER,REST,GATE,FLOOR,AIM=range(10)
CHANNELS=('total','vocabulary','copied','redirected','uniform','copiedAfterDot','otherCopy','budget','floor','aim')

def stamp(*args): print('elapsed %.2fs'%(time.monotonic()-CLOCK),*args,flush=True)
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def hashes():return {p.name:sha(p) for p in FILES}
def check(name,x):
    val=float(x.abs().max()) if isinstance(x,torch.Tensor) else abs(float(x))
    assert math.isfinite(val) and val<1e-9,(name,val)
    CHECK[name]=max(CHECK[name],val)

def interaction(a):return (a[BOTH]-a[CURR])-(a[PAST]-a[BASE])
def mlp(x,l):return x+(rms(x)@W[f'layers.{l}.first'].T).relu()@W[f'layers.{l}.second'].T
def shifted(k):return torch.cat((F.pad(k[:,:-1,:D],(0,0,1,0)),k[:,:,D:]),-1)
def head(h,l,i):
    name=f'layers.{l}.heads.{i}'
    a=m._scores(h,name,i).softmax(-1)
    return (a @ (h @ W[name+'.v'].T)) @ W[name+'.o'].T

# Incremental stock sampler. One torch Generator per page, exact stock draw order per generator.
def write_batch(first,B):
    ids=torch.full((B,T+1),tilde,dtype=torch.long)
    rng=[torch.Generator().manual_seed(first+b) for b in range(B)]
    ks={}; vs={}; last={}; probs=[]
    def read(h,name,i,t):
        if t==0:
            ks[name]=torch.empty(B,T,H);vs[name]=torch.empty(B,T,H)
            last[name]=torch.zeros(B,D)
        q=h@W[name+'.q'].T;k=h@W[name+'.k'].T
        ks[name][:,t,:D]=last[name];ks[name][:,t,D:]=k[:,D:];last[name]=k[:,:D]
        s=(ks[name][:,:t+1]@q[:,:,None]).squeeze(-1)/math.sqrt(H)+W[f'position.{i}'][t,:t+1]
        if name=='pointer':return s
        vs[name][:,t]=h@W[name+'.v'].T
        return (s.softmax(-1)[:,None,:]@vs[name][:,:t+1]).squeeze(1)@W[name+'.o'].T
    for t in range(T):
        x=m.embed[ids[:,t]]
        for l in range(2):
            h=rms(x)
            a=read(h,f'layers.{l}.heads.0',0,t)+read(h,f'layers.{l}.heads.1',1,t)
            x=mlp(x+a,l)
        u=rms(x)
        s=read(u,'pointer',2,t)
        p=torch.cat((u@m.unembed.T+W['bias'][t],s),1).softmax(1)
        pr=p[:,:V].scatter_add(1,ids[:,:t+1],p[:,V:]);probs.append(pr)
        lp=pr.log();lp[:,1]=-torch.inf
        draw=(lp/.85).softmax(1)
        ids[:,t+1]=torch.cat([torch.multinomial(row,1,generator=g) for row,g in zip(draw,rng)])
    # All positions against the unmodified forward, not just chosen tokens.
    for ix in torch.arange(B).split(16):
        pred=torch.stack([v[ix] for v in probs],1)
        check('cached generation vs stock',pred-m.forward(ids[ix,:T]).exp())
    return ids

def generate():
    allids=torch.cat([write_batch(SEED+i,64) for i in range(0,N,64)])
    assert allids.shape==(N,81) and (allids[:,0]==tilde).all() and (allids!=1).all()
    texts=[m.decode(row) for row in allids.tolist()]
    selected=[0,63,129,397,512,680,877,N-1]
    for i in selected:assert texts[i]==poem(m,SEED+i),(i,'draw mismatch')
    path=HERE/'fresh.jsonl'
    with path.open('w',encoding='utf8') as out:
        for i,s in enumerate(texts): print(json.dumps({'seed':SEED+i,'text':s},ensure_ascii=False),file=out)
    print(f'fresh stock bare ~, 80 draws, temperature 0.85, ＊ masked. seeds {SEED}..{SEED+N-1}, {N} poems; t=0..79.')
    print('Daughter.generate exact replay',len(selected),'of',len(selected),'indices',selected,'| fresh.jsonl sha256',sha(path))
    print('unique fresh 80-query pages',len(set(s[:T] for s in texts)))
    return allids[:,:T],set(s[:T] for s in texts)

# For each full-page query row choose one of two fully causal histories and one
# of two current layer-0 writes. Only the diagonal's undelayed key half is local.
def dotpart(q,k,side='all'):
    hist,now=k
    if side=='delayed':return q[:,:,:D]@hist[:,:,:D].transpose(-1,-2)/math.sqrt(H)
    start=D if side=='direct' else 0
    s=q[:,:,start:]@hist[:,:,start:].transpose(-1,-2)
    s.diagonal(dim1=1,dim2=2).add_((q[:,:,D:]*(now-hist[:,:,D:])).sum(-1))
    return s/math.sqrt(H)

def run_arms(ids):
    b,t=ids.shape
    x=m.embed[ids]; h=rms(x)
    a0=head(h,0,0); a1=head(h,0,1)
    x0=[mlp(x+(a0+a1),0),mlp(x+a1,0)]
    h0=[rms(v) for v in x0]
    future=torch.ones(t,t,dtype=torch.bool).triu(1)
    add={a:0 for a in ARMS}
    for i in range(2):
        name='layers.1.heads.'+str(i)
        q,k,v=([h@W[name+'.'+part].T for h in h0] for part in 'qkv')
        bank=list(map(shifted,k))
        for p,c in ARMS:
            s=dotpart(q[c],(bank[p],k[c][:,:,D:]))+W[f'position.{i}'][:t,:t]
            a=s.masked_fill(future,-torch.inf).softmax(-1)
            mix=a@v[p]+a.diagonal(dim1=1,dim2=2)[:,:,None]*(v[c]-v[p])
            add[p,c]=add[p,c]+mix@W[name+'.o'].T
    u={(p,c):rms(mlp(x0[c]+add[p,c],1)) for p,c in ARMS}
    q={a:z@W['pointer.q'].T for a,z in u.items()}
    k={a:z@W['pointer.k'].T for a,z in u.items()}
    bank=[shifted(k[p,p]) for p in range(2)]
    keys={(p,c):(bank[p],k[p,c][:,:,D:]) for p,c in ARMS}
    ix=(ids==dot).nonzero(as_tuple=True)
    scores={}
    for a in ARMS:
        vocab=u[a][ix]@m.unembed.T+W['bias'][ix[1]]
        ptr=(dotpart(q[a],keys[a])+W['position.2'][:t,:t])[ix]
        scores[a]=torch.cat((vocab,ptr),1) # never subtract masked -infinities
    return Box(u=u,q=q,keys=keys,ix=ix,scores=scores)

def literal(ids,arm):
    # Explicit single-prefix mask and unmodified _scores, independent of bank assembly.
    p,c=arm;n=ids.shape[1]
    x=m.embed[ids]; h=rms(x); write=head(h,0,0)
    if p:write[:,:-1]=0
    if c:write[:,-1]=0
    x=mlp(x+(write+head(h,0,1)),0)
    h=rms(x); u=rms(mlp(x+(head(h,1,0)+head(h,1,1)),1))
    return torch.cat((u[0,-1]@m.unembed.T+W['bias'][n-1],m._scores(u,'pointer',2)[0,-1]))

def replay(ids,r,rows,visible,validate):
    # Stock/global checks of every selected site, all vocabulary and copy labels.
    for a,mod,tag in [(BASE,m,'stock'),(BOTH,muted,'zero-O')]:
        cache={};gold=mod.forward(ids,cache)[r.ix].exp()
        p=soft(r.scores[a],visible)
        got=p[:,:V].scatter_add(1,rows,p[:,V:])
        check(tag+' vs forward',gold-got)
        check(tag+' copy vs forward',cache['copy'][r.ix]-p[:,V:])
    if validate:
        for a in ARMS:
            for j in (0,len(rows)//4,len(rows)//2,len(rows)-1):
                n=int(r.ix[1][j])+1
                check('literal prefix scores '+str(a),literal(rows[j:j+1,:n],a)-r.scores[a][j,:V+n])

def soft(s,visible):
    return torch.cat((s[:,:V],s[:,V:].masked_fill(~visible,-torch.inf)),1).softmax(-1)

def score_parts(r,visible):
    # Additive joint scores plus the mixed products of the two single effects (X),
    # plus everything involving the mixed difference of upstream states (U).
    q=r.q
    def delta(y,a):return y[a]-y[BASE]
    def additive(y):return y[PAST]+y[CURR]-y[BASE]
    def diffs(y):return delta(y,PAST),delta(y,CURR),interaction(y),additive(y)
    qp,qc,qi,qa=diffs(q)
    kh={a:z[0] for a,z in r.keys.items()};ks={a:z[1] for a,z in r.keys.items()}
    kp,kc,ki,ka=zip(diffs(kh),diffs(ks))
    check('earlier keys independent of current',kc[0]);check('history key mixed difference',ki[0])
    def pick(z):return z[r.ix].masked_fill(~visible,0)
    def product(which):return pick(dotpart(qp,kc,which)+dotpart(qc,kp,which))
    x1=product('delayed');x2=product('direct')
    uv=interaction(r.u)[r.ix]@m.unembed.T
    up=pick(dotpart(qi,ka)+dotpart(qa,ki)+dotpart(qi,ki))
    X=x1+x2
    check('additive-state QK vs X',pick(dotpart(qa,ka)+W['position.2'][:T,:T])-additive(r.scores)[:,V:].masked_fill(~visible,0)-X)
    check('mixed copy score = X + Up',interaction(r.scores)[:,V:].masked_fill(~visible,0)-X-up)
    check('mixed vocab score = Uv',interaction(r.scores)[:,:V]-uv)
    blank=torch.zeros_like(uv)
    def ptr(j):return torch.cat((blank,j),1)
    return additive(r.scores),{1:ptr(x1),2:ptr(x2),4:torch.cat((uv,torch.zeros_like(X)),1),8:ptr(up)}

def measure(ids,r,rows,vis):
    slots=labels[rows].double(); visible=vis.double(); n=visible.sum(1,keepdim=True)
    after=F.pad(rows[:,:-1]==dot,(1,0))
    count=(slots*visible[:,:,None]).sum(1)
    noLF=count[:,0]==0
    def group(c):return (c[:,None,:]@slots).squeeze(1)
    def read(s,reroute=False):
        ab=soft(s,vis);v=ab[:,:V];b=ab[:,V:];g=b.sum(1,keepdim=True)
        voc=v@lab; cp=group(b);tot=voc+cp
        f=s[:,:V].softmax(1)@lab;c=group(s[:,V:].masked_fill(~vis,-torch.inf).softmax(1))
        check('shared vs conditional form',(1-g)*f+g*c-tot)
        check('normalization',ab.sum(1)-1)
        if noLF.any():check('no LF means no copied LF',cp[noLF,0])
        if reroute:
            # A new bin V exists only in this scatter, outside the scored vocabulary.
            aggr=v.scatter_add(1,rows,b); check('original aggregation',aggr@lab-tot)
            b0=b.clone(); s0=s.clone();ren=[]
            for j in range(len(TAGS)):
                use=slots[:,:,j].bool() & vis
                changed=rows.masked_fill(use,V)
                copies=torch.zeros(len(v),V+1).scatter_add_(1,changed,b)
                check('same budget after redirect',copies.sum(1)-g[:,0])
                check('dummy receives full copy mass',copies[:,V]-cp[:,j])
                revised=v+copies[:,:V]
                check('untouched labels after redirect',(aggr-revised)[:,~labels[:,j]])
                check('total conserved with dummy',revised.sum(1)+copies[:,V]-1)
                ren.append(revised@lab[:,j])
            red=torch.stack(ren,1)
            check('retained = vocabulary',red-voc)
            check('scores untouched by redirects',s-s0);check('slot probabilities untouched',b-b0)
        else:red=voc # algebraic shortcut for auxiliary Shapley coalitions only
        a=group(b*after)
        return torch.stack((tot,voc,cp,red,voc+g*count/n,a,cp-a,g.expand_as(tot),f,c),2)
    y={a:read(s,True) for a,s in r.scores.items()}
    A,piece=score_parts(r,vis)
    # x-delayed=1, x-direct=2, upstream vocabulary=4, upstream pointer=8.
    z={}
    for mask in (0,1,2,3,4,8,12,7,11,13,14,15):
        joint=A
        for bit,value in piece.items():
            if mask&bit:joint=joint+value
        z[mask]=read(joint,mask==0)
    check('all restored',z[15]-y[BOTH])
    out={}
    for a in ARMS:out['Y%d%d'%a]=y[a]
    out['Yadd']=z[0]
    out['I']=I=interaction(y)
    out['R']=R=z[0]-y[CURR]-y[PAST]+y[BASE]
    out['D']=I-R
    out['R+Xalone']=R+z[3]-z[0];out['R+Ualone']=R+z[12]-z[0]
    for name,ij,other in [('X',(1,2),12),('U',(4,8),3)]:
        i,j=ij
        out[name]=sum(z[o+i+j]-z[o] for o in (0,other))/2
        for k,l,part in ((i,j,('Xdelay' if name=='X' else 'Uv')),(j,i,('Xdirect' if name=='X' else 'Up'))):
            out[part]=sum(z[o+k]-z[o]+z[o+i+j]-z[o+l] for o in (0,other))/4
    check('R + X + U = I',R+out['X']+out['U']-I)
    check('nested X sum',out['Xdelay']+out['Xdirect']-out['X'])
    check('nested U sum',out['Uv']+out['Up']-out['U'])
    check('component mass sums',torch.stack([v[:,:,TOT]-v[:,:,VOC]-v[:,:,CP] for v in out.values()]))
    for tag,i,arms in [('I',I,y),('R',R,{**y,BOTH:z[0]})]:
        g0,f0,c0=y[BASE][:,:,GATE],y[BASE][:,:,FLOOR],y[BASE][:,:,AIM]
        mid=interaction({a:(w[:,:,GATE]-g0)*(w[:,:,AIM]-w[:,:,FLOOR]-c0+f0) for a,w in arms.items()})
        diag=torch.stack(((1-g0)*i[:,:,FLOOR],g0*i[:,:,AIM],(c0-f0)*i[:,:,GATE],mid),2)
        check('budget identity '+tag,diag.sum(2)-i[:,:,TOT])
        out['budget'+tag]=torch.cat((diag,diag[:,:,:2].sum(2,keepdim=True),diag[:,:,2:].sum(2,keepdim=True)),2)
    # Unscaled score-level information: means of target slots per stop, not slot-pooled.
    out['scoreV']=(piece[4][:,:V]@lab)/lab.sum(0)
    for name,s in [('scoreXdelay',piece[1]),('scoreXdirect',piece[2]),('scoreUp',piece[8]),('scoreX',piece[1]+piece[2]),('scorePtr',interaction(r.scores))]:
        out[name]=group(s[:,V:]*vis)/count.clamp(min=1)
    out['count']=count
    return out

def collect(ids,anchor=False):
    cols=defaultdict(list);meta=[]
    for bi,batch in enumerate(ids.split(32)):
        r=run_arms(batch); page,t=r.ix
        if not len(t):continue
        rows=batch[page];vis=torch.arange(T)[None,:]<=t[:,None]
        prev=F.pad(rows[:,:-1]==dot,(1,0))
        lf=(rows==newline)&vis
        meta.append(torch.stack((page+bi*32,t,lf.sum(1),(lf&prev).sum(1),((rows==tilde)&vis&prev).sum(1)),1))
        replay(batch,r,rows,vis,bi%8==0)
        if anchor:
            j={}
            for a,s in r.scores.items():
                probs=soft(s,vis)
                j[a]=probs[:,newline]+(probs[:,V:]*lf).sum(1)
            cols['I'].append(interaction(j))
        else:
            for k,v in measure(batch,r,rows,vis).items():cols[k].append(v)
        if bi==0 or (bi+1)%16==0:stamp('reference' if anchor else 'fresh','pages',32*(bi+1))
    idx=torch.cat(meta)
    assert torch.equal(idx[:,:2],(ids==dot).nonzero())
    data={k:torch.cat(v) for k,v in cols.items()}
    assert all(a.isfinite().all() for a in data.values())
    return idx,data

def anchor():
    texts=[]
    for a,n,pin in ARCHIVES:
        path=HERE.parent/'20261224-wave5-D42'/f'poems-{a}.jsonl.gz'
        assert sha(path)==pin
        with gzip.open(path,'rt',encoding='utf8') as f: block=[json.loads(next(f))[:T] for _ in range(n)]
        texts.append(block)
        print('D119 D42',path.name,'sha256',pin,'reference pages',n)
    meta,d=collect(torch.tensor([m.encode(s) for s in texts[0]]),True)
    assert len(meta)==28580
    for label,sel,ref in [('noLF',meta[:,2]==0,-.5283),('hasLF',meta[:,2]>0,2.2387)]:
        got=float(100*d['I'][sel].mean())
        print(f'D119 A reference total {len(meta)}, {label} n={int(sel.sum())} target {ref:+.4f} pp got {got:+.7f} pp; tolerance 0.0001 pp')
        assert abs(got-ref)<.0001
    stamp('D119 ANCHOR PASS')
    return texts

# Sampling keeps the page as cluster. The mean estimand still weights every site equally.
def boot():
    g=torch.Generator().manual_seed(BS)
    idx=torch.randint(N,(NB,N),generator=g)
    return torch.zeros(NB,N).scatter_add_(1,idx,torch.ones(idx.shape))

def paired(values,sel,page,bw):
    sub=page[sel];den=torch.bincount(sub,minlength=N).double()
    x=values[sel].reshape(len(sub),-1)
    sums=torch.zeros(N,x.size(1)).index_add_(0,sub,x)
    point=sums.sum(0,keepdim=True)/den.sum()
    res=(bw@sums)/(bw@den[:,None])
    assert torch.isfinite(res).all()
    return torch.cat((point,res),0).reshape((NB+1,)+values.shape[1:])

def ci(x):
    low,high=torch.quantile(x[1:],torch.tensor([.025,.975]))
    return float(x[0]),float(low),float(high)
def fmt(x):
    a,b,c=ci(x)
    return f'{a:+.4f} [{b:+.4f}, {c:+.4f}]'
def line(x):return ' | '.join(fmt(y) for y in x.T)
def pct(x):return f'{100*float(x.double().mean()):.3f}%'

def report(meta,d):
    page,t,nlf,npair,nst=meta.T
    print(f'\nFRESH {N} poems, {len(page)} full stops. Paired 95% percentile intervals, {NB} whole-poem resamples, seed {BS}.')
    print('D119 interval planning only [+2.0516, +2.4278], projected 95%% half-width %.3f pp, 80%% MDE %.2f pp'%((2.4278-2.0516)/2*math.sqrt(2048/N),(2.4278-2.0516)/2*math.sqrt(2048/N)*2.80/1.96))
    print('One earlier LF is enough for hasLF. bothPairs = both 。LF and 。~ earlier. Pooled sites, strictly prior history, equal weight per stop.')
    print('Y00 stock, Y10 past, Y01 current, Y11 both off, Yadd additive joint (levels %); interactions I=Y11-Y01-Y10+Y00, R=Yadd-Y01-Y10+Y00, D=I-R (pp).')
    print('X = pointer cross-product credit, U = upstream state credit. Xdelay/Xdirect split X; Uv/Up split U. R+Xalone and R+Ualone are interaction outcomes, not credits.')
    print('Raw next probabilities: no mask, no temperature. Score means in logit units. Order for paired columns: LF | ~ | 我 | ordinary (dummy excluded).')
    bw=boot(); groups={'all':page>=0,'noLF':nlf==0,'hasLF':nlf>0,'bothPairs':(npair>0)&(nst>0)}
    estimates={}; counts={}
    main=['Y00','Y10','Y01','Y11','Yadd','I','R','D','X','U','R+Xalone','R+Ualone','Xdelay','Xdirect','Uv','Up']
    for group,sel in groups.items():
        counts[group]=int(torch.unique(page[sel]).numel())
        print(f'\n{group} stops={int(sel.sum())} contributing poems={counts[group]}, mean t={float(t[sel].double().mean()):.2f}, mean earlier LF={float(nlf[sel].double().mean()):.3f}')
        values=torch.stack([d[k] for k in main],1)*100
        s=dict(zip(main,paired(values,sel,page,bw).unbind(1)));estimates[group]=s
        for k in main:
            print(group,k,'total'.ljust(14),line(s[k][:,:,TOT]))
            for j in (VOC,CP): print(group,k,CHANNELS[j].ljust(14),line(s[k][:,:,j]))
            if k in ('I','R','D','Y00','Y10','Y01','Y11','Yadd'):
                for j in (RED,UNI,AFTER,REST,FLOOR,AIM):print(group,k,CHANNELS[j].ljust(14),line(s[k][:,:,j]))
                print(group,k,'copy budget',fmt(s[k][:,0,GATE]))
        for k in ('I','R'):
            print(group,k,'same-stop loss to dummy',line(s[k][:,:,TOT]-s[k][:,:,RED]))
            print(group,k,'same-stop minus uniform',line(s[k][:,:,TOT]-s[k][:,:,UNI]))
            print(group,k,'LF minus ~ total',fmt(s[k][:,0,TOT]-s[k][:,1,TOT]))
            print(group,k,'LF minus 我 total',fmt(s[k][:,0,TOT]-s[k][:,2,TOT]))
            print(group,k,'LF + ~ total',fmt(s[k][:,0,TOT]+s[k][:,1,TOT]))
            b=paired(d['budget'+k]*100,sel,page,bw)
            for j,w in enumerate(('floor_at_g00','aim_at_g00','gate_at_stock_mix','gate_mix_cross','fixed_budget_total','budget_terms_total')):
                print(group,k,w,line(b[:,:,j]))
        raw=d['I'][sel,:,TOT]; redirected=d['I'][sel,:,RED]
        for j,target in enumerate(TAGS):
            print(group,target,'site signs: I>0',pct(raw[:,j]>0),'redirected<0',pct(redirected[:,j]<0),
                  'I>0 to redirected<0',pct((raw[:,j]>0)&(redirected[:,j]<0)),
                  'I<0 to redirected>0',pct((raw[:,j]<0)&(redirected[:,j]>0)))
        print(group,'vocabulary score interaction (ordinary: equal-weight entries)',line(paired(d['scoreV'],sel,page,bw)))
        keys=['scorePtr','scoreX','scoreXdelay','scoreXdirect','scoreUp']
        for j,target in enumerate(TAGS):
            elig=sel&(d['count'][:,j]>0)
            if not elig.any():
                print(group,target,'no eligible copy slots');continue
            av=paired(torch.stack([d[k][:,j] for k in keys],1),elig,page,bw)
            print(group,target,'mean per eligible stop over its matching slots, n='+str(int(elig.sum())),
                  ' | '.join(k+' '+fmt(x) for k,x in zip(keys,av.T)))
    def lf(gr,tag,part=TOT):return estimates[gr][tag][:,0,part]
    yes='hasLF'; no='noLF'
    i=lf(yes,'I');red=lf(yes,'I',RED)
    criteria=[('H1',[('negative I before LF',-lf(no,'I')),('positive I with LF',i)]),
              ('H2',[('positive I with LF',i),('negative I after redirect',-red),('paired loss',i-red)]),
              ('H3',[('positive I with LF',i),('R-D',lf(yes,'R')-lf(yes,'D'))]),
              ('H4',[('X',lf(yes,'X')),('X-U',lf(yes,'X')-lf(yes,'U'))])]
    ok=0;unresolved=0
    print('\nBets all require each signed test lower > 0, minimum 150 poems in relevant stratum.')
    for key,tests in criteria:
        eligible=counts[yes]>=150 and (key!='H1' or counts[no]>=150)
        for label,val in tests:
            est,lo,hi=ci(val)
            print(key,label,fmt(val),'half-width %.4f pp'%((hi-lo)/2))
        if not eligible:
            verdict='UNRESOLVED'; unresolved+=1
        elif all(ci(v)[1]>0 for _,v in tests):verdict='PASS';ok+=1
        else:verdict='MISS (opposite)' if any(ci(v)[2]<0 for _,v in tests) else 'MISS (imprecise)'
        print(key,verdict)
    verdict='UNRESOLVED' if unresolved else 'SUPPORTED' if ok==4 else 'PARTIALLY SUPPORTED' if ok else 'REFUTED'
    print(f'D188 {verdict} {ok}/4')

def save(meta,d):
    keys=['Y00','Y10','Y01','Y11','Yadd','I','R','D','X','U','Xdelay','Xdirect','Uv','Up','R+Xalone','R+Ualone']
    cols=[(key,j) for key in keys for j in ([TOT,VOC,CP,RED,UNI,AFTER,REST,GATE,FLOOR,AIM] if key in ('I','R') else [TOT,VOC,CP])]
    fields=[k+'_'+CHANNELS[j] for k,j in cols]
    vals=torch.stack([d[k][:,:,j] for k,j in cols],2)
    path=HERE/'sites.tsv.gz'
    with gzip.open(path,'wt',encoding='utf8',compresslevel=2) as f:
        print('seed','t','nLF','nDotLF','nDotTilde','target',*fields,sep='\t',file=f)
        for (b,t,n,p,q),rows in zip(meta.tolist(),vals):
            for target,row in zip(TAGS,rows.tolist()):
                print(SEED+b,t,n,p,q,target,*('%.12g'%x for x in row),sep='\t',file=f)
    print('sites.tsv.gz in probability units, one row per stop and target. Rows',len(meta)*len(TAGS),'sha256',sha(path))

def main():
    global m,W,muted,labels,lab,newline,tilde,dot
    pre=hashes();print('D188 EIM-1 start sha256',pre,flush=True);assert pre['model.safetensors']==PIN
    m=load(threads=1);W=m.W
    assert m.embed.device.type=='cpu' and torch.get_num_threads()==1 and m.embed.dtype==torch.float64
    assert m.c['width']==H and m.c['vocab']==V and m.c['layers']==m.c['heads']==2
    muted=copy(m);muted.W=m.W.copy();name='layers.0.heads.0.o';muted.W[name]=torch.zeros_like(W[name])
    newline,tilde,dot=m.encode('\n~。')
    labels=torch.tensor([[c=='\n',c=='~',c=='我',c not in '~，。？！\n ＊'] for c in m.vocab])
    lab=labels.double();assert lab.sum(0).tolist()==[1,1,1,376]
    print('L0H0 knocks, downstream L1H0 L1H1. CPU threads=1 float64, 384 logits; width 128, shifted 64. Ordinary excludes',repr(m.decode((~labels[:,-1]).nonzero().flatten().tolist())))
    ref=anchor()
    ids,fresh=generate()
    overlap=[len(set(group)&fresh) for group in ref];print('overlap D119 A, B (full query pages)',overlap);assert not any(overlap)
    stamp('sampling PASS')
    meta,d=collect(ids)
    for k,v in CHECK.items(): print('gate',k,'%0.6e'%v)
    print('max check error %.6e (threshold 1e-9)'%max(CHECK.values()))
    save(meta,d);report(meta,d)
    text=poem(m,20261227);(HERE/'poem.txt').write_text(text+'\n',encoding='utf8')
    print('separate ritual stock poem seed 20261227',repr(text))
    post=hashes(); print('D188 end sha256',post);assert pre==post
    stamp('PASS gates, source, PREREG and weights unchanged. DONE')

if __name__=='__main__':
    with open('output.txt','w',encoding='utf8',buffering=1) as f, redirect_stdout(f):
        try:main()
        except Exception:
            traceback.print_exc(file=f);raise
