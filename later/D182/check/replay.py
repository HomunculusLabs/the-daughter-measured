"""D182-v: independent bilinear fixed-prefix replay. No worker code imported."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import csv, json, gzip, math, time, hashlib, traceback, contextlib
from unittest.mock import patch
import torch as t
sys.path.insert(0,str(Path('../../tools').resolve()))
from common import load, WDIR, ROOT
import daughter

src=Path('../20261227-burn-D182')
old=src.with_name('20261227-burn-D113')
weights=Path(WDIR)/'model.safetensors'
pin='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
base_seed=1822727001
n=2048
T=80
K=199
B=400
labels=[('real',0)]+[(a,i) for a in ('A','E') for i in range(K)]
D=len(labels)
cols=['H_P','H_L','N_P','N_L']
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
gen=lambda seed:t.Generator().manual_seed(seed)
mx=lambda x:float(x.abs().max())
length=lambda x:t.linalg.vector_norm(x,dim=-1,keepdim=True)
scale=lambda x:t.sqrt((x*x).mean(-1,keepdim=True)+1e-6)
def table(path):
    with (gzip.open if path.suffix=='.gz' else open)(path,'rt',encoding='utf8') as f:
        return list(csv.DictReader(f,delimiter='\t'))
def values(rows,names):return t.tensor([[float(r[k]) for k in names] for r in rows])
def compare(label,X,Y,tol=1e-9):
    assert X.shape==Y.shape,(label,X.shape,Y.shape)
    e=mx(X-Y)
    print('CHECK',label,'cells',X.numel(),'max_abs',f'{e:.6g}','limit',tol)
    assert e<=tol,(label,e)

def inputs(m):
    # Verify the actual artifact hashes, including the predecessor data.
    out=(src/'output.txt').read_text()
    assert out.startswith((src/'measurement.log').read_text()) and out.endswith('GATES PASS. D182 done.\n')
    files=[weights,Path(ROOT)/'daughter.py',Path(WDIR)/'config.json']+[src/x for x in ('analyze.py','summarize.py','measurement.log','PREREG.md','sites.tsv','geometry.tsv','counts.tsv','holdout.jsonl','pool.tsv','resamples.tsv','splits.tsv.gz','poem.txt')]+[old/x for x in ('holdout.jsonl','trace.tsv','frozen.tsv','analyze.py')]
    for p in files:
        digest=sha(p);print('SHA256',digest,p)
        assert digest in out
    assert sha(old/'frozen.tsv')=='c346733f7440bfd88c400cb0734266a55624d7999fd1dcfd328a602fdc48b698'
    assert sha(src/'PREREG.md')=='b210766657a4c40df9684b6ae1042941576126ac520481cb9af3008135835d46'
    assert sha(weights)==pin
    fr=[r for r in table(old/'frozen.tsv') if r['role'] in ('original','anchor')]
    assert [r['role'] for r in fr]==['original']*48+['anchor']
    for j,r in enumerate(fr):
        assert int(r['row'])==j and m.encode(r['pair'])==[int(r['cueID']),int(r['targetID'])]
    pairs=[r['pair'] for r in fr];cues=list(dict.fromkeys(p[0] for p in pairs[:-1]))
    assert len(set(pairs))==49 and pairs[-1]=='歲月' and len(cues)==44
    print('D113 panel',len(pairs)-1,'pairs',len(cues),'cues','anchor',pairs[-1])
    return pairs,cues

def splits(m,cues):
    w=m.W; ids=m.encode(''.join(cues));long=(w['descriptors'].T@w['input.meaning'].T)[ids];short=w['input.word'].T[ids];S=m.embed[ids]
    compare('transposed product vs embedding',long+short,S,1e-12)
    long=(w['input.meaning']@w['descriptors']).T[ids]
    compare('stock product vs embedding',long+short,S,0)
    unit=S/length(S);along=(long*unit).sum(-1,keepdim=True)*unit;radius=length(long-along)
    G=table(src/'geometry.tsv');assert [row['cue'] for row in G]==cues
    geo=t.cat([length(long),length(short),length(S),length(along)/length(S),radius,scale(S)/scale(long),scale(S)/scale(short)],1)
    compare('geometry.tsv',geo,values(G,list(G[0])[1:]),1e-12)
    print('P longer',f'{int((length(long)>length(short)).sum())}/{len(cues)}','L gain larger',int((geo[:,6]>geo[:,5]).sum()))
    _,sv,V=t.linalg.svd(m.embed,full_matrices=False)
    coverage=(sv**2).cumsum(0)/m.embed.square().sum();rank=int(t.searchsorted(coverage,0.9))+1
    print('E basis dimensions',rank,'previous',f'{coverage[rank-2]:.5%}','energy',f'{coverage[rank-1]:.5%}')
    orig=t.stack([long,short],1).unsqueeze(1);banks=[orig]
    for basis,seed in [(t.eye(S.size(1)),18202),(V[:rank],18203)]:
        # Projection in the ambient coordinates onto span(basis) intersect S-perp.
        z=t.randn(len(cues),K,basis.size(0),generator=gen(seed))@basis
        s=((S@basis.T)@basis).unsqueeze(1)
        u=z-s*((s*z).sum(-1,True)/(s*s).sum(-1,True));u=u/length(u)
        p=along[:,None]+u*radius[:,None];y=t.stack((p,S[:,None]-p),2)
        errors=[mx(y.sum(2)-S[:,None]),mx(length(y)-length(orig)),mx((u*unit[:,None]).sum(-1)),mx(u-(u@basis.T)@basis),mx((y[:,:,0]*y[:,:,1]).sum(-1)-(long*short).sum(-1,True))]
        print('Draws',K,'seed',seed,'max errors sum/norm/perp/membership/dot',*[f'{v:.4g}' for v in errors]);assert max(errors)<1e-11
        banks.append(y)
    return S,t.cat(banks,1)

def bare(m,pairs,cues,S,parts):
    assert t.equal(m.W['bias'],m.W['bias'][:1].expand_as(m.W['bias']))
    read=lambda x:(x@m.unembed.T+m.W['bias'][0]).softmax(-1)
    base=read(S/scale(S));sums=parts.sum(2)
    compare('recombined bare all tokens',read(sums/scale(sums)),base[:,None].expand(-1,D,-1))
    result=[];p0=[]
    for cue,target in pairs:
        i=cues.index(cue);j=m.id[target];p0.append(base[i,j]);a=parts[i]
        result.append(t.cat([read(a/scale(S[i]))[...,j],read(a/scale(a))[...,j]],1))
    return t.stack(p0),t.stack(result)

def pages(m,where,seed):
    text=[]
    for j,line in enumerate((where/'holdout.jsonl').read_text().splitlines()):
        item=json.loads(line);s=item['text'];assert set(item)=={'seed','text'} and item['seed']==seed+j
        assert len(s)==T+1 and s[0]=='~' and 1 not in m.encode(s)
        text.append(s)
    assert len(text)==n
    if where==src:
        spots=[0,1,2,511,1023,1535,2047]
        for i in spots:assert text[i]==m.generate('~',80,temperature=.85,seed=seed+i)
        assert m.generate('~',80,temperature=.85,seed=20261227)==(src/'poem.txt').read_text()
        print('generate() exact',spots,'including worker 3/3 and ritual seed 20261227')
    return t.tensor([m.encode(s) for s in text])

def select(m,cues,ids):
    rng=gen(18201);rows=[];flat=ids[:,:T].flatten()
    for c in cues:
        idx=t.where(flat==m.id[c])[0];sel=idx[t.randperm(idx.numel(),generator=rng)[:160]]
        rows.extend((base_seed+k//T,k%T,c) for k in sel.tolist())
    sites=table(src/'sites.tsv');assert sorted(rows)==[(int(r['seed']),int(r['position']),r['cue']) for r in sites]
    pick=t.zeros(n,T,dtype=t.bool)
    for seed,idx,c in rows:pick[seed-base_seed,idx]=True
    assert pick.sum()==len(sites)
    print('seed 18201 cap 160 sites.tsv exact',len(sites),'sites from',len(ids),'poems')
    return pick

class Fixed:
    # Collapse the attention into two bilinear maps, one on each of the adjacent
    # normalized states, and move OV before attention. No shifted K or Q cache.
    def __init__(self,m):
        self.m=m;w=m.W;self.d=m.embed.size(1);self.maps=[];self.ff=[]
        for layer in range(2):
            self.ff.append(tuple(w[f'layers.{layer}.{s}'].T.contiguous() for s in ['first','second']))
        for j in range(5):
            name=f'layers.{j//2}.heads.{j%2}' if j<4 else 'pointer'
            q=w[name+'.q'];k=w[name+'.k'];a,b=[qq.T@kk/math.sqrt(self.d) for qq,kk in zip(q.chunk(2),k.chunk(2))]
            value=(w[name+'.o']@w[name+'.v']).T.contiguous() if j<4 else None
            pos=w['position.'+str(j%2 if j<4 else 2)][:T,:T].clone();pos[t.ones(T,T,dtype=t.bool).triu(1)]=-t.inf
            self.maps.append((a,b,value,pos))
    def cache(self,ids):
        # Record exactly the five intact normalizers and normalized states in the stock forward.
        norm=daughter.rms_norm;states=[];den=[]
        def hook(x):
            states.append(norm(x));den.append(scale(x));return states[-1]
        self.ids=ids
        with patch.object(daughter,'rms_norm',hook):self.lp=self.m.forward(ids)
        assert len(den)==5;self.den=t.cat(den,-1);self.history=[]
        for j,(a,b,v,pos) in enumerate(self.maps):
            h=states[j-j%2];prior=t.zeros_like(h);prior[:,1:]=h[:,:-1]@a.T
            self.history.append((prior+h@b.T,prior,h@v if v is not None else None))
    def step(self,r,col,bank,y):
        batch,draws=bank.shape[:2];span=int(col.max())+1;idx=t.arange(batch)
        orig=bank.sum(2);x=t.cat([orig[:,:,None],bank,bank],dim=2).reshape(batch,-1,self.d)
        held=self.den[r,col]
        def normalize(j):
            div=scale(x).view(batch,draws,5,1);div[:,:,1:3]=held[:,None,None,j,None]
            return x/div.view(batch,-1,1)
        def read(z,j):
            a,b,v,pos=self.maps[j];history,previous,val=self.history[j]
            q=z@history[r,:span].transpose(-1,-2)
            q[idx,:,col]=((z@b+previous[r,col,None])*z).sum(-1)
            q+=pos[col,None,:span]
            if v is None:return q
            att=q.softmax(-1);past=val[r,:span];past[idx,col]=0
            return att@past+(z@v)*att[idx,:,col,None]
        for layer,(first,second) in enumerate(self.ff):
            z=normalize(layer*2)
            x=x+read(z,layer*2)+read(z,layer*2+1)
            x=x+(normalize(layer*2+1)@first).relu()@second
        z=normalize(4);ptr=read(z,4);voc=z@self.m.unembed.T+self.m.W['bias'][col,None,:]
        p=t.cat((voc,ptr),-1).softmax(-1).view(batch,draws,5,-1)
        vocab,copy=p.split([voc.shape[-1],span],-1);labels=self.ids[r,:span]
        check=vocab[:,:,0].scatter_add(2,labels[:,None,:].expand(-1,draws,-1),copy[:,:,0])
        err=mx(check-self.lp[r,col,None].exp());assert err<1e-9,err
        # Only gather the requested symbols, adding their copy mass by matching the past labels.
        core=vocab.gather(-1,y[:,None,None,:].expand(-1,draws,5,-1))
        same=(labels[:,:,None]==y[:,None,:]).to(vocab.dtype)
        take=core+(copy.flatten(1,2)@same).view_as(core)
        return take,err

def measure(m,pairs,cues,parts,ids,pick=None):
    fresh=pick is not None;label='fresh' if fresh else 'archive';f=Fixed(m)
    lookup=t.full((len(m.vocab),),-1,dtype=t.long);lookup[m.encode(''.join(cues))]=t.arange(len(cues))
    targets=[m.encode(''.join(b for a,b in pairs if a==c)) for c in cues]
    Y=t.nn.utils.rnn.pad_sequence([t.tensor(v) for v in targets],batch_first=True)
    rr,tt=t.where(lookup[ids[:,:T]]>=0);cc=lookup[ids[rr,tt]]
    sampled=pick[rr,tt] if fresh else t.zeros_like(rr,dtype=t.bool)
    matched=t.where(sampled)[0];ordr=t.full_like(rr,-1);ordr[matched]=t.arange(len(matched))
    allsites=t.empty(len(rr),5,Y.size(1));paired=t.empty(len(matched),D,5,Y.size(1))
    print(label,'all distinct sites',len(rr),'matched',len(matched),'panels',D if fresh else 1)
    start=time.monotonic();errs=[0.,0.];steps=0
    for i in range(0,n,32):
        f.cache(ids[i:i+32,:T]);loc=t.where((rr>=i)&(rr<i+32))[0]
        if fresh:
            # Under causal masking these are the exact step distributions for the saved prefixes.
            lp=f.lp.clone();lp[:,:,1]=-t.inf;sampler=(lp/.85).softmax(-1)
            for j,p in enumerate(sampler):
                g=gen(base_seed+i+j)
                replay=t.cat([t.multinomial(one,1,generator=g) for one in p])
                assert t.equal(replay,ids[i+j,1:]),(i+j,t.where(replay!=ids[i+j,1:]))
                steps+=T
        for mode,width in [(0,144),(1,1)]:
            for u in loc[sampled[loc]==bool(mode)].split(width):
                if not len(u):continue
                bank=parts[cc[u],:D if mode else 1]
                result,err=f.step(rr[u]-i,tt[u],bank,Y[cc[u]])
                errs[mode]=max(errs[mode],err)
                allsites[u]=result[:,0]
                if mode:paired[ordr[u]]=result
        if (i+32)%256==0 or i==0:print(label,'pages',i+32,'elapsed',round(time.monotonic()-start,1),'s',flush=True)
    print(label,'intact all-token errors, unsampled / paired',errs,'seeded draws exact',steps)
    assert t.isfinite(allsites).all() and t.isfinite(paired).all()
    meta=[];pool=[];rot=[];minwt=n
    if fresh:
        repl=t.randint(n,(B,n),generator=gen(18204));weights=t.stack([t.bincount(v,minlength=n) for v in repl]).double()
        boot=t.zeros(B,D,2,dtype=t.long)
    for a,b in pairs:
        c=cues.index(a);y=targets[c].index(m.id[b]);u=t.where(cc==c)[0];sub=u[sampled[u]]
        meta.append([len(u),len(rr[u].unique()),len(sub),len(rr[sub].unique())]);pool.append(allsites[u,:,y].mean(0))
        if fresh:
            site=paired[ordr[sub],:,:,y];rot.append(site.mean(0))
            if (a+b)!=pairs[-1]:
                w=weights[:,rr[sub]];total=w.sum(-1,True);minwt=min(minwt,float(total.min()));assert minwt>0
                avg=((w@site[:,:,1:].flatten(1))/total).reshape(B,D,2,2)
                odds=avg/(1-avg);margin=(odds[:,:,:,0]/odds[:,:,:,1]).log()
                h0,h1=margin.unbind(-1);boot[:,:,0]+=(h0>=.1)&(h1<=-.1);boot[:,:,1]+=(h0<=-.1)&(h1>=.1)
    if not fresh:return t.tensor(meta),t.stack(pool)
    print('Paired resampling seed 18204, min weighted exposure',minwt)
    return t.tensor(meta),t.stack(pool),t.stack(rot),boot

def report(pairs,X,tag):
    for limit in (.00,.10,.25):
        z=(X/(1-X)).reshape(*X.shape[:-1],2,2)
        h,n=(z[...,0]/z[...,1]).log().unbind(-1);d=max(limit,1e-10)
        f=(h>=d)&(n<=-d);r=(h<=-d)&(n>=d)
        print(tag,'margin',f'{limit:.2f}','actual F R T',int(f[:-1,0].sum()),int(r[:-1,0].sum()),f'{int((f[:-1,0]|r[:-1,0]).sum())}/48', 'pairs',' '.join(p for p,k in zip(pairs[:-1],(f|r)[:-1,0]) if k))
        if limit==.1:
            for name,start in [('A',1),('E',K+1)]:
                if start>=X.size(1):continue
                block=slice(start,start+K);tot=(f|r)[:-1,block].sum(0);F=int(f[:-1,block].sum());R=int(r[:-1,block].sum())
                print(tag,name,'mean',f'{tot.double().mean():.3f}','F R',F,R,f'{F}/{F+R}',f'{F/(F+R):.2%}','empty',int((tot==0).sum()),'max',int(tot.max()))

@t.inference_mode()
def main():
    print('D182-v start',sha(Path('PREREG.md')),'model sha256',sha(weights));assert sha(weights)==pin
    m=load(threads=1);assert t.get_num_threads()==1 and m.embed.device.type=='cpu' and m.embed.dtype==t.float64
    t.set_default_dtype(t.float64)
    pairs,cues=inputs(m);S,X=splits(m,cues);b0,b=bare(m,pairs,cues,S,X)
    archived=table(old/'trace.tsv')[:len(pairs)];assert [r['pair'] for r in archived]==pairs
    compare('D113 bare',t.cat([b0[:,None],b[:,0]],1),values(archived,['bare_intact']+['bare'+k for k in cols]))
    rows=table(src/'splits.tsv.gz');assert [(r['pair'],r['family'],int(r['panel'])) for r in rows]==[(p,a,j) for p in pairs for a,j in labels]
    compare('splits.tsv.gz bare',b.flatten(0,1),values(rows,['bare_'+k for k in cols]));report(pairs,b,'bare')
    ids=pages(m,src,base_seed);pick=select(m,cues,ids)
    prev=pages(m,old,1132727001);assert not set(map(tuple,prev.tolist()))&set(map(tuple,ids.tolist()))
    meta0,p0=measure(m,pairs,cues,X,prev);compare('D113 counts',meta0[:,:2].double(),values(archived,['sites','poems']),0)
    compare('D113 full',p0,values(archived,['full_intact']+cols));report(pairs,p0[:,None,1:],'D113 archive full')
    meta,pool,rot,boot=measure(m,pairs,cues,X,ids,pick)
    records=table(src/'pool.tsv');assert [r['pair'] for r in records]==pairs
    compare('pool.tsv counts',meta.double(),values(records,['all','all_pages','selected','selected_pages']),0)
    compare('pool.tsv probabilities',t.cat([b0[:,None],pool[:,:1],rot[:,0,:1],pool[:,1:]],1),values(records,['bare_intact','full_pool_intact','full_selected_intact']+cols))
    compare('paired intact means',rot[:,:,0],rot[:,:1,0].expand(-1,D))
    compare('splits.tsv.gz full',rot[:,:,1:].flatten(0,1),values(rows,['full_'+k for k in cols]))
    report(pairs,rot[:,:,1:],'full');report(pairs,pool[:,None,1:],'full pool')
    i=pairs.index('聽見');print('聽見 intact H_P H_L N_P N_L',*[f'{u:.4%}' for u in rot[i,0]],'E mean',*[f'{u:.4%}' for u in rot[i,K+1:].mean(0)])
    r=table(src/'resamples.tsv');assert [(int(z['replicate']),z['family'],int(z['panel'])) for z in r]==[(j,a,k) for j in range(B) for a,k in labels]
    compare('resamples.tsv F and R',boot.flatten(0,1).double(),values(r,['F','R']),0)
    tot=boot.sum(-1).double()
    for name,k in [('A',1),('E',K+1)]:
        delta=tot[:,0]-tot[:,k:k+K].mean(1)
        print('95% stability',name,'positive',f'{int((delta>0).sum())}/{B}',*[f'{v:.2f}' for v in t.quantile(delta,t.tensor([.025,.975]))])
    print('D182-v end',sha(Path('PREREG.md')),'model sha256',sha(weights));assert sha(weights)==pin
    print('INDEPENDENT REPLAY PASS')

if __name__=='__main__':
    with open('replay.log','w',buffering=1) as log,contextlib.redirect_stdout(log):
        try:main()
        except Exception:traceback.print_exc(file=log);raise
