"""D187. From the assigned run directory: dispatcher/dpy analyze.py
No model writes. Index convention: t is a query, j is the run opener, both zero-based.
"""
import sys
sys.dont_write_bytecode = True
import time, hashlib, gzip, json, math, random, traceback
from pathlib import Path
from collections import defaultdict, Counter
from contextlib import redirect_stdout
from types import SimpleNamespace as NS
R = Path(__file__).resolve().parent
assert Path.cwd() == R
sys.path.insert(0, str(R.parents[1]))
import torch as th
from torch.nn.functional import pad
from tools.common import load, poem, WDIR
from daughter import rms_norm as norm
th.set_num_threads(1)
th.set_grad_enabled(False)
th.set_default_dtype(th.float64)
START=time.monotonic()
PIN='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
DESIGN='1daf0984575b53600651205cd4886f2bb0d513a385f9c5b2e574d881a833c913'
WF=Path(WDIR)/'model.safetensors'
A42=R.parent/'20261224-wave5-D42'
OLD=[('on',2048,'154232d091c2854b7593f9ccd25a50697f6f8bb456199fb370aa526641117bdd'),
     ('fresh-on',1024,'437cbda1681e232f5fa0d821a31b2f8f32033a4dd01fe5c0ff0367357f6294e6')]
MAIN,CAL,SIZE,NC,LEN=187270001,187260001,2048,256,112
NREP=3000
TEMP=.85
H00,H01,H10,H11=['layers.%d.heads.%d'%(l,i) for l in (0,1) for i in (0,1)]
PTR='pointer'; SCALE=128**.5
GATES=defaultdict(float)
MODES=['ON','OFF']
SIGNS='~。，？！\n ＊'
DONORS='ADNTPZUV'
SEEN_REF=Counter()

def stamp(*args):
    print('elapsed=%.2fs'%(time.monotonic()-START),*args,flush=True)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def inputs():return {p.name:sha(p) for p in (WF,WF.parent/'config.json',WF.parents[2]/'daughter.py',R/'analyze.py',R/'PREREG.md')}
def check(label,x):
    err=float(x.abs().max()) if isinstance(x,th.Tensor) else abs(x)
    assert err<1e-9 and math.isfinite(err),(label,err)
    GATES[label]=max(GATES[label],err)
def ffn(x,l):
    return x+(norm(x)@W[f'layers.{l}.first'].T).relu()@W[f'layers.{l}.second'].T

def stepper(start,n):
    """Incremental stock generation. K[:64] is written in advance into the next slot."""
    ids=th.full((n,LEN+1),T,dtype=th.long)
    gen=[th.Generator().manual_seed(i) for i in range(start,start+n)]
    ks={name:th.zeros(n,LEN,128) for name in [H00,H01,H10,H11,PTR]}
    vs={name:th.empty(n,LEN,128) for name in [H00,H01,H10,H11]}
    def scores(h,name,i,t):
        q=h@W[name+'.q'].T; k=h@W[name+'.k'].T; bank=ks[name]
        if t+1<LEN:bank[:,t+1,:64]=k[:,:64]
        bank[:,t,64:]=k[:,64:]
        return th.bmm(bank[:,:t+1],q.unsqueeze(-1)).squeeze(-1)/SCALE+W[f'position.{i}'][t,:t+1]
    def write(h,name,i,t):
        v=vs[name]; v[:,t]=h@W[name+'.v'].T
        a=scores(h,name,i,t).softmax(-1)
        return th.bmm(a[:,None,:],v[:,:t+1])[:,0]@W[name+'.o'].T
    raw=th.empty(n,LEN,384)
    for t in range(LEN):
        x=M.embed[ids[:,t]]
        for l,names in enumerate(((H00,H01),(H10,H11))):
            h=norm(x); x=ffn(x+(write(h,names[0],0,t)+write(h,names[1],1,t)),l)
        z=norm(x)
        a=th.cat((z@M.unembed.T+W['bias'][t],scores(z,PTR,2,t)),1).softmax(-1)
        p=a[:,:384].scatter_add(1,ids[:,:t+1],a[:,384:]);raw[:,t]=p
        lp=p.log();lp[:,1]=-th.inf
        draw=(lp/TEMP).softmax(-1)
        ids[:,t+1]=th.cat([th.multinomial(row,1,generator=g) for row,g in zip(draw,gen)])
    check('cached generation raw vs stock all steps',raw-M.forward(ids[:,:LEN]).exp())
    return ids

def generate(first,n,label):
    pages=[]
    for offset in range(0,n,128):
        pages.append(stepper(first+offset,min(128,n-offset)))
        if (offset+128)%512==0:stamp(label,'generated',offset+128)
    y=th.cat(pages)
    assert y.shape==(n,LEN+1) and not (y==1).any() and (y[:,0]==T).all()
    text=[M.decode(row) for row in y.tolist()]
    for i in [0,n//2,n-1]:assert text[i]==poem(M,first+i,n=LEN,temperature=TEMP)
    path=Path(label+'.jsonl')
    with path.open('w',encoding='utf8') as f:
        for i,s in enumerate(text):print(json.dumps({'seed':first+i,'poem':s},ensure_ascii=False),file=f)
    print(label,f'poems={n} seeds={first}..{first+n-1} bare ~, {LEN} draws temp {TEMP}, t=0..{LEN-1}; generate replays 3/3 sha256={sha(path)}')
    return y

def select(ids):
    # Scalar scan stops before the queried dot; no future characters in the rule.
    rows=[]; counts=Counter()
    for p,seq in enumerate(ids.tolist()):
        seen=set(); prior=[];last=None
        for t,tok in enumerate(seq):
            if t and seq[t-1]==D and tok in (N,T):seen.add(tok)
            prior.append(len(seen)==2)
            if tok==D:
                counts['dot']+=1
                if prior[t]:
                    counts['mixed']+=1
                    j=last+1
                    if j==t:counts['empty']+=1
                    elif seq[last] not in (D,N,T):counts['other']+=1
                    else:rows.append([p,t,j,seq[last],int(prior[last-1]) if last else 0])
            if tok in signset:last=t
    md=th.tensor(rows,dtype=th.long);p,t,j,mark,strict=md.T
    assert len(md)+counts['other']+counts['empty']==counts['mixed']
    prev=pad(ids[:,:-1]==D,(1,0))
    mixed=((prev & (ids==N)).long().cumsum(1)>0)&((prev & (ids==T)).long().cumsum(1)>0)
    prevsign=th.where(signs[ids],th.arange(ids.size(1)),-1).cummax(1).values
    last=pad(prevsign[:,:-1],(1,0),value=-1)
    mt=ids.gather(1,last.clamp_min(0));elig=(ids==D)&mixed&(last+1<th.arange(ids.size(1)))&((mt==D)|(mt==N)|(mt==T))
    assert th.equal(elig.nonzero(),md[:,:2]) and th.equal(last[p,t]+1,j) and th.equal(mark,ids[p,j-1])
    assert th.equal(strict.bool(),mixed[p,j-2]) and (t>j).all() and (j>=2).all()
    print('eligibility',dict(counts),'eligible',len(rows),'distinct poems',len(p.unique()),'vector-scan match')
    return md

def shift(k):return th.cat((pad(k[:,:-1,:64],(0,0,1,0)),k[:,:,64:]),-1)

def stock(ids,validate=False):
    x=M.embed[ids];h=norm(x);att={};vv={};out={}
    for l,names in enumerate(((H00,H01),(H10,H11))):
        h=norm(x)
        for i,name in enumerate(names):
            att[name]=M._scores(h,name,i).softmax(-1)
            vv[name]=h@W[name+'.v'].T
            out[name]=(att[name]@vv[name])@W[name+'.o'].T
        x=x+(out[names[0]]+out[names[1]])
        if not l:pre0=x
        else:pre1=x
        x=ffn(x,l)
    z=norm(x);key=shift(z@W['pointer.k'].T)
    back=pad(att[H00].diagonal(-1,1,2),(1,0))
    first=(~signs[ids])&pad(signs[ids][:,:-1],(1,0))
    dropped=pre0-(first*back)[...,None]*pad(OV[ids[:,:-1]],(0,0,1,0))
    dv=norm(ffn(dropped,0))@W[H10+'.v'].T-vv[H10]
    check('no change off post-sign rows',dv[~first])
    st=NS(ids=ids,pre0=pre0,pre1=pre1,att=att,v=vv,out=out,z=z,key=key,back=back,all_delta=dv)
    if validate:
        cache={};st.gold=M.forward(ids,cache).exp();st.cp=cache['copy']
        for name in att:check('all attention vs stock',cache[name]-att[name])
    return st

def anchor():
    """Historical gate ONLY. q=1 on D119: current L0H0 off, self K updated."""
    old=[]
    for name,n,sig in OLD:
        path=A42/('poems-'+name+'.jsonl.gz');assert sha(path)==sig
        with gzip.open(path,'rt',encoding='utf8') as f:old.append([json.loads(next(f))[:80] for i in range(n)])
    data=th.tensor([M.encode(s) for s in old[0]])
    diff=[]
    for ids in data.split(32):
        st=stock(ids);b,t=(ids==D).nonzero(as_tuple=True);x=ffn(M.embed[ids[b,t]]+st.out[H01][b,t],0)
        h=norm(x);delta=0;ix=th.arange(len(b));later=th.arange(ids.size(1))[None]>t[:,None]
        def read(h,k,name,i):
            key=k[b].clone();key[ix,t,64:]=h@W[name+'.k'][64:].T
            s=th.bmm(key,(h@W[name+'.q'].T).unsqueeze(-1)).squeeze(-1)/SCALE+W[f'position.{i}'][t,:ids.size(1)]
            return s.masked_fill(later,-th.inf)
        y=x
        for i,name in enumerate((H10,H11)):
            k=shift(norm(ffn(st.pre0,0))@W[name+'.k'].T)
            a=read(h,k,name,i).softmax(-1)
            val=st.v[name][b].clone();val[ix,t]=h@W[name+'.v'].T
            y=y+th.bmm(a[:,None],val)[:,0]@W[name+'.o'].T
            if not i:delta=th.bmm(a[:,None],st.all_delta[b])[:,0]@W[name+'.o'].T
        def last(row):
            z=norm(ffn(row,1));s=read(z,st.key,PTR,2)
            mix=th.cat((z@M.unembed.T+W['bias'][t],s),1).softmax(-1)
            return mix[:,:384].scatter_add(1,ids[b],mix[:,384:])[:,[N,T]]
        diff.append(last(y+delta)-last(y))
    delta=th.cat(diff);assert len(delta)==28580
    effect=delta.mean(0)*100;err=float((effect-th.tensor([1.7234,4.7441])).abs().max())
    print(f'D119 anchor (only) D42 on pages=2048 80 queries/poem stops={len(delta)} all past sign→word, closing L0H0 off, historical pointer self K live. LF={effect[0]:+.4f} ~={effect[1]:+.4f} pp error={err:.8f}')
    assert err<.0001
    stamp('PASS D119 anchor')
    return set(old[0]+old[1])

def donors(y,md):
    # Calibration only. The result is held fixed when the main pages are resampled.
    a=[]
    for p,t,j,mark,strict in md.tolist():a.append((p,j,mark))
    b,j,src=th.tensor(a).T
    h=norm(M.embed[y[:,:LEN]])
    att=M._scores(h,H00,0).softmax(-1)
    values=att[b,j,j-1];e=float(values.mean())
    print(f'calibration e={e:.8f} pooled one-back over {len(md)} sites, '+' '.join(f'{s}={float(values[src==id].mean()):.7f}' for s,id in zip('DNT',(D,N,T))))
    assert 0<e<1
    rng=random.Random(18731);wordlist=y[~signs[y]].tolist()
    def pair():
        u=v=rng.choice(wordlist)
        while u==v:v=rng.choice(wordlist)
        return [u,v]
    pairs=[]; seen=set()
    while len(pairs)<39:
        xy=pair(); k=tuple(sorted(xy))
        if k in seen:continue
        seen.add(k);pairs.append(xy)
    xy=th.tensor(pairs);directions=OV[xy[:,0]]-OV[xy[:,1]]
    radius=(OV[N]-OV[T]).norm()
    offsets=directions/directions.norm(dim=1,keepdim=True)*(radius/2)
    mid=(OV[N]+OV[T])/2
    panel=th.stack((mid+offsets,mid-offsets),1)
    check('panel midpoint',panel.mean(1)-mid)
    check('panel swap lengths',(panel[:,0]-panel[:,1]).norm(dim=1)-radius)
    print(f'word seed 18731 calibration word tokens={len(wordlist)} types={len(set(wordlist))} panel size={len(panel)} matched OV distance={radius:.8f}')
    return e,panel,pairs,pair

def direct(ids,j,e,uv,kind,coef):
    """Reference: rebuild one prefix and literally edit a single value row before O.
    Use stock cache for attention; no modified state is ever used to compute a key.
    """
    cache={};M.forward(ids[None],cache)
    x=M.embed[ids];h=norm(x);edit=None
    for l,names in enumerate(((H00,H01),(H10,H11))):
        adds=[]
        for name in names:
            a=cache[name][0];v=h@W[name+'.v'].T
            adds.append((a@v)@W[name+'.o'].T)
            if name==H00:
                vals=v.clone();weights=a[j].clone()
                vals[j-1]={'A':v[j-1],'D':V[D],'N':V[N],'T':V[T],'P':V[[D,N,T]].mean(0),'Z':th.zeros(128),'U':V[uv[0]],'V':V[uv[1]]}[kind]
                if coef=='e':weights[j-1]=e
                alt=(weights@vals)@W[name+'.o'].T
            if name==H10:
                vals=v.clone();vals[j]=edit@W[name+'.v'].T
                last=((a[-1]@vals)@W[name+'.o'].T)
        if not l:
            edit=norm(ffn(x[j]+alt+adds[1][j],0))
        else:
            new=norm(ffn(x[-1]+last+adds[1][-1],1))
        x=ffn(x+adds[0]+adds[1],l);h=norm(x)
    q=new@W['pointer.q'].T;key=h@W['pointer.k'].T
    s=(key[:,64:]@q[64:]+pad(key[:-1,:64]@q[:64],(1,0)))/SCALE+W['position.2'][len(ids)-1,:len(ids)]
    voc=new@M.unembed.T+W['bias'][len(ids)-1]
    prob=th.cat((voc,s)).softmax(0)
    return th.stack((prob[:384].index_add(0,ids,prob[384:]),voc.softmax(0)))[:,[N,T]]

class Reader:
    """Independent final rows in a batch. No reference to a changed key or changed attention."""
    def __init__(self,st,b,t):
        self.st,self.b,self.t=st,b,t
        self.page=st.ids[b];self.keys=st.key[b]
        self.pos=W['position.2'][t,:st.ids.size(1)].masked_fill(th.arange(st.ids.size(1))>t[:,None],-th.inf)
        self.bias=W['bias'][t];self.x=st.pre1[b,t];self.ix=th.arange(len(t))
        self.slots=th.stack((self.page==N,self.page==T),2).double()
        self.golden=st.gold[b,t]
    def logits(self,change):
        z=norm(ffn(self.x[:,None]+change,1))
        v=z@M.unembed.T+self.bias[:,None]
        s=th.bmm(z@W['pointer.q'].T,self.keys.transpose(1,2))/SCALE+self.pos[:,None]
        return v,s
    def score(self,v,s,valid=False):
        p=th.cat((v,s),2).softmax(-1);q=p[:,:,384:]
        on=p[:,:,[N,T]]+th.bmm(q,self.slots);off=v.softmax(-1)[:,:,[N,T]]
        if valid:
            act=p[:,:,:384].scatter_add(2,self.page[:,None].expand_as(q),q)
            check('ON stock full row',act[:,0]-self.golden)
            check('ON copy slots stock',q[:,0]-self.st.cp[self.b,self.t])
            check('ON gather',act[:,:,[N,T]]-on)
            check('OFF stock full row',v[:,0].softmax(-1)-(self.st.z[self.b,self.t]@M.unembed.T+self.bias).softmax(-1))
        return th.stack((on,off),2)
    def run(self,change,valid=False):return self.score(*self.logits(change),valid)
    def setup(self,j):
        st,b,t=self.st,self.b,self.t
        self.j=j
        self.a=st.back[b,j];self.beta=st.att[H10][b,t,j]
        self.src=st.ids[b,j-1]
        self.base=st.pre0[b,j]-self.a[:,None]*OV[self.src]
        self.old=st.v[H10][b,j]
    def propagate(self,write):
        h=norm(ffn(self.base[:,None]+write,0))
        dv=h@W[H10+'.v'].T-self.old[:,None]
        return (self.beta[:,None,None]*dv)@W[H10+'.o'].T
    def grid(self,e,uv,refs):
        a=self.a;src=self.src;L=len(a);r={}
        vals=th.stack((OV[src],*(OV[t].expand(L,-1) for t in (D,N,T)),OV[[D,N,T]].mean(0).expand(L,-1),th.zeros_like(self.old),OV[uv[:,0]],OV[uv[:,1]]),1)
        for co,c in [('a',a),('e',th.full_like(a,e))]:
            delta=self.propagate(c[:,None,None]*vals)
            if co=='a': check('actual native vs unchanged',delta[:,0])
            v,s=self.logits(delta);ans=self.score(v,s,co=='a')
            for i,k in enumerate(DONORS):r[co+k]=ans[:,i]
            for tok,kind in zip((D,N,T),'DNT'):
                mask=src==tok
                if mask.any():check('actual vs reinsert identical sign',r[co+'A'][mask]-r[co+kind][mask])
            # Hybrids indexed by vocabulary donor then pointer-query donor.
            r[co+'NT']=self.score(v[:,2:3],s[:,3:4])[:,0]
            r[co+'TN']=self.score(v[:,3:4],s[:,2:3])[:,0]
            for i in refs:
                for k in DONORS:
                    ids=self.page[i,:int(self.t[i])+1]
                    gold=direct(ids,int(self.j[i]),e,uv[i],k,co)
                    check('direct prefix '+co+' '+k,r[co+k][i]-gold)
                    SEEN_REF[co+k]+=1
        check('zero donor equal vs native',r['aZ']-r['eZ'])
        return r
    def directions(self,e,panel):
        answers=[]
        for arr in panel.split(10):
            p=self.run(self.propagate(e*arr.flatten(0,1)[None]))
            y=p[...,0].log()-p[...,1].log()
            answers.append(y[:,0::2]-y[:,1::2])
        return th.cat(answers,1)

def collect(ids,md,uv,e,panel):
    rows=[];meta=[];d=defaultdict(list);panel_results=[];ref_idx=set(th.linspace(0,len(md)-1,18).round().long().tolist())
    for offset in range(0,len(ids),32):
        idx=((md[:,0]>=offset)&(md[:,0]<offset+32)).nonzero().flatten()
        if not len(idx):continue
        st=stock(ids[offset:offset+32],True)
        for x in idx.split(112):
            rows.append(x);b,t,j=md[x,:3].T;b=b-offset
            F=Reader(st,b,t);F.setup(j)
            refs=[i for i,k in enumerate(x.tolist()) if k in ref_idx]
            first=F.grid(e,uv[x],refs)
            for k,y in first.items():d['1'+k].append(y)
            panel_results.append(F.directions(e,panel))
            allchange=(st.att[H10]@st.all_delta)@W[H10+'.o'].T
            d['allZ'].append(F.run(allchange[b,t,None])[:,0])
            mask=(t-j)>=2
            att=th.stack((F.a,F.beta,th.zeros_like(F.a),th.zeros_like(F.a)),1)
            if mask.any():
                G=Reader(st,b[mask],t[mask]);G.setup(j[mask]+1)
                refs2=[i for i,k in enumerate(x[mask].tolist()) if k in ref_idx]
                second=G.grid(e,uv[x[mask]],refs2)
                check('same pages, both shams',first['aA'][mask]-second['aA'])
                att[mask,2]=G.a;att[mask,3]=G.beta
                swap=((F.beta[mask]-G.beta)[:,None]*(G.old-F.old[mask]))@W[H10+'.o'].T
                second['swap']=G.run(swap[:,None])[:,0]
                for k,y in second.items():d['2'+k].append(y)
            meta.append(att)
        if (offset+32)%512==0:stamp('analyzed pages through',offset+32)
    assert th.equal(th.cat(rows),th.arange(len(md)))
    result={k:th.cat(v) for k,v in d.items()}
    for k,v in result.items():
        assert len(v)==(int((md[:,1]-md[:,2]>=2).sum()) if k[0]=='2' else len(md))
        assert th.isfinite(v).all() and (v>0).all() and (v.sum(2)<=1).all()
    print('direct prefix count per condition',dict(SEEN_REF));assert min(SEEN_REF.values())>18
    return result,th.cat(meta),th.cat(panel_results)

LF,ST,B,L,Q=range(5)
FIELDS=['LF%','~%','B%','L(nat)','Q%']
def features(y):
    n,t=y.unbind(-1)
    return th.stack((100*n,100*t,100*(n+t),n.log()-t.log(),100*n/(n+t)),-1)

def contrasts(r,co):
    a,d,n,t,p,z,u,v=[r[co+k] for k in DONORS]
    nt,tn=r[co+'NT'],r[co+'TN']
    via_v=((n-tn)+(nt-t))/2;via_q=((n-nt)+(tn-t))/2
    check('two-order allocation',via_v+via_q-(n-t));check('OFF query term',via_q[:,1])
    return {'N-T':n-t,'D-N':d-n,'D-T':d-t,'A-P':a-p,'Z-A':z-a,'Z-P':z-p,
            'Z-D':z-d,'Z-N':z-n,'Z-T':z-t,'W-P':(u+v)/2-p,'U-V':u-v,
            'N-T.vocabulary':via_v,'N-T.query':via_q}

def mult_weights():
    rng=th.Generator().manual_seed(18732)
    w=th.zeros(NREP,SIZE)
    for piece in w.split(250):
        ix=th.randint(SIZE,piece.shape,generator=rng)
        piece.scatter_add_(1,ix,th.ones(piece.shape))
    assert (w.sum(1)==SIZE).all()
    return w

def boot(bw,pg,values):
    # Returns pooled query averages and their paired poem-resampled counterparts.
    packed=th.stack(list(values.values()),1);s=packed.shape[1:];n=len(pg)
    den=th.bincount(pg,minlength=SIZE);valid=den>0
    sums=th.zeros(SIZE,packed[0].numel()).index_add_(0,pg,packed.flatten(1))
    w=bw[:,valid]; bs=(w@sums[valid])/(w@den[valid,None].double())
    assert th.isfinite(bs).all()
    data=th.cat((sums.sum(0,keepdim=True)/n,bs)).view(-1,*s)
    check('pooled vs direct',data[0]-packed.mean(0))
    return dict(zip(values,data.unbind(1)))

def ci(x):
    lo,hi=th.quantile(x[1:],th.tensor([.005,.995]))
    return float(x[0]),float(lo),float(hi)
def cistr(x):
    y,l,h=ci(x);return f'{y:+.5f} [{l:+.5f}, {h:+.5f}]'
def precision(x):
    y,l,h=ci(x);se=float(x[1:].std());return f'{cistr(x)} halfwidth={(h-l)/2:.5f} SE={se:.5f} MDE80={3.42*se:.5f}'
def fmt(arr):return ' '.join(f'{float(v):+.5f}' for v in arr)
def print_rows(label,vals):
    print(label, ' | '.join(FIELDS))
    for k,x in vals.items():
        print('  %-17s'%k,fmt(x.mean(0)))

def save_rows(md,uv,att,result):
    # Preserve the two probabilities for every condition, enough to reconstruct every main contrast.
    f=Path('sites.tsv');long=(md[:,1]-md[:,2]>=2)
    order=list(result);outs=[]
    for k in order:
        y=result[k]
        if k[0]=='2':
            z=th.full((len(md),2,2),th.nan);z[long]=y;y=z
        outs.append(y.flatten(1))
    data=th.cat((att,*outs),1).tolist()
    with f.open('w',encoding='utf8') as file:
        print('seed','t','j','mark','earlierBoth','U','V','a1','beta1','a2','beta2',*[k+'.'+m+'.'+v for k in order for m in MODES for v in ('LF','T')],sep='\t',file=file)
        for (pg,t,j,mark,s),don,row in zip(md.tolist(),uv.tolist(),data):
            print(MAIN+pg,t,j,{D:'D',N:'N',T:'T'}[mark],s,*M.decode(don),*row,sep='\t',file=file)
    print('sites.tsv rows',len(md),'sha256',sha(f),'raw probabilities. Invalid second position: a2,beta2=0, outcomes nan. 1/2=receiver a/e=coefficient; NT/TN=vocabulary then pointer-query donor.')

def panel_summary(panel,pairs,first):
    means=panel.mean(0);main=first.mean(0)[:,L];nb=(means.abs()>=main.abs()).sum(0)
    print('\nPANEL equal-alpha j. Directions with equal L0 projected difference length; not a permutation test. Per-pair mean L shifts ON OFF:')
    for pair,row in zip(pairs,means):print('  ',M.decode(pair),fmt(row))
    for i,m in enumerate(MODES):
        x=means[:,i].abs()
        print(f'{m} |N-T|={main[i].abs():.5f} matched pairs >= {int(nb[i])}/39 median={x.median():.5f} p95={th.quantile(x,.95):.5f} max={x.max():.5f}')
    return nb

def cuts(md,att,co,delta):
    pg,t,j,src,s=md.T;length=t-j
    groups={'all':length>0,'actualD':src==D,'actualN':src==N,'actualT':src==T,
            'len1':length==1,'len2':length==2,'len3-5':(length>=3)&(length<=5),'len6+':length>=6,
            'priorBothBeforeMark':s.bool(),'notBefore':~s.bool(),'firstHalf':pg<SIZE//2,'secondHalf':pg>=SIZE//2}
    print('\nSTRATA',co,'sites poems mean_a mean_beta | ON then OFF: L(N-T) L(D-N) L(D-T) B(N-T) B(Z-P) B(Z-A) L(A-P) B(A-P)')
    for k,g in groups.items():
        n=int(g.sum());print(f'{k:21s} {n} {len(pg[g].unique())}',end=' ')
        if n:
            print(fmt(att[g,:2].mean(0)),end=' ')
            for i in range(2):
                print('|',fmt([delta[c][g,i,col].mean() for c,col in [('N-T',L),('D-N',L),('D-T',L),('N-T',B),('Z-P',B),('Z-A',B),('A-P',L),('A-P',B)]]),end=' ')
        print()

def report(md,att,result,panel,pairs,e):
    pg,t,j,src,strict=md.T;long=t-j>=2
    n1=len(pg.unique());n2=len(pg[long].unique())
    print(f'\nMAIN {len(pg)} sites in {n1} poems. length>=2: {int(long.sum())} sites in {n2} poems. Pairs strictly before mark: {int(strict.sum())} sites.')
    print(f'Paired 99% percentile intervals {NREP} resamples of {SIZE} poems, seed=18732, nominal two-sided alpha=0.01 MDE80 approx. 3.42 SE; calibration & directions fixed.')
    print('D=。 N=LF T=~ P=pooled DNT A=actual Z=zero U,V=word donors W=average outcomes of U,V. a=native e=equalized. Q=LF share of pair; B=sum; L=ln(LF/~). Levels %, changes pp except L nats.')
    print(f'Mean a1={att[:,0].mean():.6f} stdev={att[:,0].std():.6f} beta1={att[:,1].mean():.6f} e={e:.8f}')
    print('length>=2 a1 beta1 a2 beta2',fmt(att[long].mean(0)))
    bw=mult_weights()
    pos={k:{key[1:]:features(y) for key,y in result.items() if key.startswith(k)} for k in '12'}
    first=pos['1'];second=pos['2']
    for r in (first,second):
        for k,x in list(r.items()):
            if len(k)==2 and k[1]=='Z':check('combined mass',x[:,:,LF]+x[:,:,ST]-x[:,:,B])
    contrasts_by={}
    for ix,r in pos.items():
        native=r['aA'];act=r['eA']-native;pool=r['aP']-native;both=r['eP']-native
        parts={'eA-aA':act,'aP-aA':pool,'eP-aA':both,'interaction':both-act-pool}
        if ix=='1':parts['allZ-aA']=features(result['allZ'])-native
        else:parts['L1wordswap-aA']=r['swap']-native
        for co in 'ae':contrasts_by[ix,co]=contrasts(r,co)
        for i,m in enumerate(MODES):
            print_rows(f'\nPOSITION {ix} {m} levels',{k:x[:,i] for k,x in r.items() if len(k)==2})
            print_rows(f'POSITION {ix} {m} factorial and scale checks',{k:x[:,i] for k,x in parts.items()})
            if ix=='1':
                bp=boot(bw,pg,parts)
                for k,x in bp.items():print('  CI',k,'L',cistr(x[:,i,L]),'B',cistr(x[:,i,B]))
            for co in 'ae':
                print_rows(f'POSITION {ix} {m} {co} contrasts',{k:x[:,i] for k,x in contrasts_by[ix,co].items()})
    exceeded=panel_summary(panel,pairs,contrasts_by['1','e']['N-T'])
    status={}
    for co in 'ae':
        delta=contrasts_by['1',co]; delta2=contrasts_by['2',co]
        cuts(md,att,co,delta)
        bs=boot(bw,pg,delta)
        pair=boot(bw,pg[long],{str(i)+k:(delta[k][long] if i==1 else delta2[k]) for k in ['N-T','Z-P','U-V'] for i in [1,2]})
        for i,m in enumerate(MODES):
            key=m,co
            print(f'\nESTIMATES {m} {co} first position. Paired 99% intervals L (nats) | B (pp) | Q (pp)')
            for k,x in bs.items():
                print(f'  {k:18s} {cistr(x[:,i,L])} | {cistr(x[:,i,B])} | {cistr(x[:,i,Q])}')
            for k in ['N-T','D-N','D-T','Z-P','Z-A','U-V','A-P']:
                x=delta[k][:,i]
                print(f'  {k} geometric odds factor={x[:,L].mean().exp():.6f} mean |L|={x[:,L].abs().mean():.5f} negative L share={float((x[:,L]<0).double().mean()):.5f} mean |B|={x[:,B].abs().mean():.5f} positive B share={float((x[:,B]>0).double().mean()):.5f}')
                print('     individual pp LF',cistr(bs[k][:,i,LF]),'~',cistr(bs[k][:,i,ST]))
            for k in ['N-T','Z-P','U-V']:
                f=pair['1'+k][:,i];s=pair['2'+k][:,i]
                print('  length>=2',k,'first L',cistr(f[:,L]),'second L',cistr(s[:,L]),'first B',cistr(f[:,B]),'second B',cistr(s[:,B]))
            posdiff=pair['1N-T'][:,i,L].abs()-pair['2N-T'][:,i,L].abs()
            c1=bs['Z-P'][:,i,B];w=bs['W-P'][:,i,B];l=bs['N-T'][:,i,L]
            halves=[float(delta['N-T'][mask,i,L].mean()) for mask in (pg<SIZE//2,pg>=SIZE//2)]
            print(f'TESTS {m} {co}:')
            for name,x in [('B Z-P',c1),('B W-P',w),('L N-T',l),('L abs(mean) first minus second',posdiff)]:print(' ',name,precision(x))
            br=ci(c1)[1]>1 and ci(w)[1]>0 and all(bs['Z-'+k][0,i,B]>0 for k in 'DNT')
            effect,low,high=ci(l)
            ident='negative' if high<-.05 and max(halves)<0 else 'positive' if low>.05 and min(halves)>0 else 'small' if low>-.05 and high<.05 else 'unresolved'
            special=ci(posdiff)[1]>0 and int(exceeded[i])<=1
            status[key]=(br,ident,special)
            print(f'  common={br} identity={ident} L halves={fmt(halves)} position_bound_positive={ci(posdiff)[1]>0} control_exceed={int(exceeded[i])}/39')
    print('\nREGISTERED: common lower bound >1.00 pp Z-P and >0 W-P, each sign positive point; identity outside ±0.05 nat same side across a/e plus half directions; selectivity needs identity, equal-c position lower>0 and <=1/39 in both modes.')
    passed=[]
    for m in MODES:
        res=[status[m,c] for c in 'ae'];com=all(x[0] for x in res); ident=res[0][1]==res[1][1] and res[0][1] in ('positive','negative')
        spec=ident and res[1][2];passed.append([com,ident,spec])
        print(m,'common',com,'identity',ident,'N-T polarity a/e',res[0][1],res[1][1],'selective',spec)
    decisions=[all(v) for v in zip(*passed)];k=sum(decisions)
    print('JOINT common, identity, selective',decisions)
    decision=('SUPPORTED' if k==3 else 'PARTIALLY SUPPORTED' if k else 'REFUTED at bars') if n1>=300 and n2>=150 else 'UNRESOLVED (coverage)'
    print(f'D187 {decision} {k}/3')

def main():
    global W,M,D,N,T,signset,signs,OV,V
    sig=inputs();print('D187 START sha256',sig)
    assert sig['model.safetensors']==PIN and sha('PREREG.md').split()[0]==DESIGN
    M=load(threads=1);W=M.W
    assert th.get_num_threads()==1 and M.embed.device.type=='cpu' and M.embed.dtype==th.float64
    D,N,T=M.encode('。\n~');signs=th.tensor([s in SIGNS for s in M.vocab]);signset=set(M.encode(SIGNS))
    assert len(signset)==int(signs.sum())==8
    V=norm(M.embed)@W[H00+'.v'].T;OV=V@W[H00+'.o'].T
    print('D187 CPU float64 1 thread. L0H0 sign → first character → L1H0 value at 。; L0H1, L1H1 fixed; all pointer keys frozen in main. ON joint; OFF vocabulary only. Raw T=1 no mask. Nonwords:',repr(SIGNS))
    old=anchor()
    y=generate(CAL,NC,'calibration');meta=select(y[:,:LEN]);e,panel,pairs,make_pair=donors(y,meta)
    pages=generate(MAIN,SIZE,'main');ids=pages[:,:LEN]
    text=set(M.decode(tokens) for tokens in ids[:,:80].tolist());overlap=len(text&old)
    print('D119 A+B full first 80-query overlap with main',overlap,'unique main',len(text));assert not overlap
    md=select(ids);uv=th.tensor([make_pair() for _ in md]);assert not signs[uv].any() and (uv[:,0]!=uv[:,1]).all()
    result,att,matched=collect(ids,md,uv,e,panel)
    save_rows(md,uv,att,result)
    report(md,att,result,matched,pairs,e)
    for label,v in GATES.items():print(f'gate {label}: max err={v:.6e}')
    print(f'All numerical gates max {max(GATES.values()):.6e} tolerance 1e-9')
    ritual=poem(M,20261227);Path('poem.txt').write_text(ritual+'\n',encoding='utf8')
    print('separate stock ritual seed=20261227',repr(ritual))
    after=inputs();print('D187 END sha256',after);assert sig==after
    stamp('D187 PASS gates, inputs unchanged, DONE')

if __name__=='__main__':
    with open('output.txt','w',encoding='utf8',buffering=1) as f,redirect_stdout(f):
        try:main()
        except Exception:
            traceback.print_exc(file=f);raise
