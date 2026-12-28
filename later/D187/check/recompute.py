"""Run via campaign dpy. Independent D187 measurement using stock attention cache.
All donor modifications operate before O. Re-form the reads with the donor row
omitted, NOT by differencing the study's stored outputs or importing study code.
"""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import csv, json, gzip, re, random, hashlib, math
from collections import defaultdict
from contextlib import redirect_stdout
import torch as t
import torch.nn.functional as F
here=Path(__file__).resolve().parent
assert Path.cwd()==here and here.name=='20261227-burn-D187-v'
sys.path.insert(0,str(here.parents[1]))
from tools.common import load, WDIR
src=here.with_name('20261227-burn-D187')
old=here.with_name('20261227-burn-D119')
weights=Path(WDIR)/'model.safetensors'
def digest(file):return hashlib.sha256(file.read_bytes()).hexdigest()
def snapshot():return {f.name if f.parent==src else str(f):digest(f) for f in [*sorted(src.iterdir()),weights,weights.with_name('config.json'),weights.parents[2]/'daughter.py',here/'PREREG.md',here/'recompute.py'] if f.is_file()}
errors=defaultdict(float)
count=defaultdict(int)
def chk(key,x,y):
    assert x.shape==y.shape,(key,x.shape,y.shape)
    if not x.numel():return
    err=(x-y).abs().max().item();assert math.isfinite(err) and err<1e-9,(key,err)
    errors[key]=max(errors[key],err);count[key]+=x.numel()
def fmt(x):return ' '.join('%+.5f'%v for v in x.flatten())
NAMES=['layers.0.heads.0','layers.0.heads.1','layers.1.heads.0','layers.1.heads.1','pointer']
SIGNS='。\n~ ＊，？！'
MARK='。\n~'
def norm(x):return x*t.rsqrt(x.square().mean(-1,keepdim=True)+1e-6)
def mat(x,i,op):return F.linear(x,W[NAMES[i]+'.'+op])
def ff(x,layer):
    base='layers.%s.'%layer
    return x+F.linear(F.relu(F.linear(norm(x),W[base+'first'])),W[base+'second'])
def contexts(ids):
    # Use stock attention and layer outputs as reference. Mask every nonword -> word one-back edge for the all-removal control.
    cache={};gold=model.forward(ids,cache)
    att=[cache[k] for k in NAMES[:4]]
    emb=model.embed[ids]; h=norm(emb);v0=mat(h,0,'v')
    rest0=emb+mat(att[1]@mat(h,1,'v'),1,'o')
    x=ff(rest0+mat(att[0]@v0,0,'o'),0)
    masked=att[0].clone()
    ib,ij=t.where(nonword[ids[:,:-1]] & ~nonword[ids[:,1:]])
    masked[ib,ij+1,ij]=0
    no_marks=mat(norm(ff(rest0+mat(masked@v0,0,'o'),0)),2,'v')
    h=norm(x); v1=mat(h,2,'v');rest1=x+mat(att[3]@mat(h,3,'v'),3,'o')
    z=norm(ff(rest1+mat(att[2]@v1,2,'o'),1))
    return att,rest0,v0,rest1,v1,no_marks,h,z,gold,cache['copy']
def scores(qs,history,index,b,stop,live=False):
    # Unshifted keys. Delay only the preceding character contribution to the score;
    # the current key half is live ONLY for the old anchor.
    q=mat(qs,index,'q'); prev,now=mat(history,index,'k').chunk(2,-1)
    pa,pb=q.chunk(2,-1); n=history.size(1)
    near=pb@now[b].transpose(-1,-2)
    if live:
        diag=(pb*mat(qs,index,'k').chunk(2,-1)[1]).sum(-1)
        near.scatter_(2,stop[:,None,None].expand(-1,len(qs[0]),1),diag.unsqueeze(-1))
    lag=F.pad(pa@prev[b,:-1].transpose(-1,-2),(1,0))
    raw=(near+lag)/math.sqrt(q.size(-1))+W[f'position.{index-2}'][stop,None,:n]
    return raw.masked_fill(t.arange(n)>stop[:,None,None],-t.inf)
def read(z,states,ids,b,stop,live=False,hybrid=False,ref=None):
    # Independent normalized sum: target vocabulary mass and sum over copy labels for each target separately.
    voc=(F.linear(z,model.unembed)+W['bias'][stop,None,:]).exp()
    ptr=scores(z,states,4,b,stop,live).exp()
    a=voc[:,:,[N,T]]; d=voc.sum(-1,keepdim=True)
    boxes=(ids[b,:,None]==t.tensor([N,T])).double()
    cp=ptr@boxes; dp=ptr.sum(-1,keepdim=True)
    if hybrid: # N-vocab/T-query, T-vocab/N-query
        a=t.cat((a,a[:,[2,3]]),1); d=t.cat((d,d[:,[2,3]]),1)
        cp=t.cat((cp,cp[:,[3,2]]),1);dp=t.cat((dp,dp[:,[3,2]]),1)
    poi=(a+cp)/(d+dp); off=a/d
    if ref is not None:
        gold,copy=ref
        chk('stock copy mass',ptr[:,0]/(d+dp)[:,0],copy[b,stop])
        raw=voc[:,0].scatter_add(1,ids[b],ptr[:,0])/(d+dp)[:,0]
        chk('stock complete distribution',raw,gold[b,stop].exp())
        chk('stock LF and tilde',poi[:,0],gold[b,stop].exp()[:,[N,T]])
    return t.stack((poi,off),2)

def historical():
    seen=set();raw=(old/'output.txt').read_text()
    for name,n in [('on',2048),('fresh-on',1024)]:
        f=here.with_name('20261224-wave5-D42')/f'poems-{name}.jsonl.gz'
        assert digest(f) in raw
        with gzip.open(f,'rt') as fd:pages=[json.loads(next(fd))[:80] for _ in range(n)]
        seen.update(pages);print('D119',name,n,digest(f))
        if name=='on':bank=t.tensor([model.encode(s) for s in pages])
    effects=[]
    for ids in bank.split(16):
        _,rest0,_,_,_,masked,h,z,_,_=contexts(ids)
        b,stop=t.where(ids==D); ix=t.arange(len(b))
        current=ff(rest0[b,stop],0); q=norm(current)[:,None,:]
        y=current[:,None,:].expand(-1,2,-1)
        for i in (2,3):
            alpha=scores(q,h,i,b,stop,True).softmax(-1)
            v=mat(h,i,'v')[b]; v[ix,stop]=mat(q[:,0],i,'v')
            write=alpha@v
            if i==2:
                v=masked[b];v[ix,stop]=mat(q[:,0],i,'v')
                write=t.cat((write,alpha@v),1)
            y=y+mat(write,i,'o')
        ans=read(norm(ff(y,1)),z,ids,b,stop,True)
        effects.append(ans[:,1,0]-ans[:,0,0])
    vals=t.cat(effects); target=vals.mean(0)*100
    anchor=next(v for v in raw.splitlines() if v.startswith('A/all q=1 oneBackSign'))
    print('D119 original:',anchor)
    print('D119 old q=1 live-self anchor',len(vals),'LF=%+.4f ~=%+.4f'%tuple(target),'pp',target.tolist())
    assert len(vals)==28580 and all('%+.4f'%v in anchor for v in target) and max(abs(target-t.tensor([1.7234,4.7441])))<.0001
    return seen

def both(s):return '。\n' in s and '。~' in s
def corpus(name,start,n):
    pages=[]; sites=[]
    with (src/(name+'.jsonl')).open() as f:
        for i,line in enumerate(f):
            row=json.loads(line);s=row['poem'];assert row=={'seed':start+i,'poem':s}
            assert len(s)==113 and s.startswith('~') and all(c in model.id and c!='＊' for c in s)
            pages.append(s)
            # Backward search on literal strings. Closing index is NOT the last generated character.
            for end in [k for k,c in enumerate(s[:-1]) if c=='。' and both(s[:k])]:
                mark=max(s.rfind(c,0,end) for c in SIGNS)
                if s[mark] in MARK and end-mark>1:
                    sites.append((i,end,mark+1,'DNT'[MARK.index(s[mark])],int(both(s[:mark]))))
    assert len(pages)==n
    for i in (0,n//2,n-1):assert model.generate('~',112,.85,start+i)==pages[i]
    # A teacher-forced trajectory is a literal replay if EVERY corresponding random draw agrees, by induction.
    pageids=t.tensor([model.encode(s) for s in pages]); offset=0
    for lines in pageids.split(24):
        lp=model.forward(lines[:,:-1]);lp[:,:,1]=-t.inf
        p=(lp/.85).softmax(-1)
        for y,probs in zip(lines,p):
            g=t.Generator().manual_seed(start+offset)
            regenerated=t.cat([t.multinomial(x,1,generator=g) for x in probs])
            assert t.equal(regenerated,y[1:]),(name,start+offset,t.where(regenerated!=y[1:]))
            offset+=1
    assert offset==n
    print(name,'new ~ pages',n,'seeds',start,start+n-1,'112 draws T=0.85 id 1 barred; exact teacher-forced draws',112*n,'literal stock replays 3/3','eligible',len(sites),'distinct contributing poems',len(set(x[0] for x in sites)))
    return pages,pageids,sites

def donors(cal,sites):
    coefs=[]
    for off in range(0,len(cal),32):
        ids=cal[off:off+32,:-1];x=norm(model.embed[ids]);a=model._scores(x,NAMES[0],0).softmax(-1)
        for i,_,j,_,_ in sites:
            if off<=i<off+len(ids):coefs.append(float(a[i-off,j,j-1]))
    e=math.fsum(coefs)/len(coefs);print('e=%.8f'%e,'calibration sites',len(coefs))
    rng=random.Random(18731); tokens=[int(c) for line in cal.tolist() for c in line if model.vocab[c] not in SIGNS]
    def pair():
        u=rng.choice(tokens)
        while True:
            v=rng.choice(tokens)
            if v!=u:return (u,v)
    choices={}
    while len(choices)<39:
        p=pair();choices.setdefault(frozenset(p),p)
    panel=list(choices.values());dist=(vo[N]-vo[T]).norm()
    u,v=t.tensor(panel).T
    spread=(values[u]-values[v])*(dist/(vo[u]-vo[v]).norm(dim=-1))[:,None]
    mid=(values[N]+values[T])/2
    tests=t.stack((mid+spread/2,mid-spread/2),1)
    projected=mat(tests,0,'o')
    chk('matched panel center',projected.mean(1),((vo[N]+vo[T])/2).expand(39,-1))
    chk('matched panel distance',(projected[:,0]-projected[:,1]).norm(dim=1),dist.expand(39))
    print('word tokens',len(tokens),'types',len(set(tokens)),'seed 18731; distinct pairs',len(panel),'distance %.8f'%dist)
    return e,pair,panel,tests.flatten(0,1)

def sitefile(md,pair):
    vals=[];uv=[]
    with (src/'sites.tsv').open() as f:
        rows=csv.reader(f,delimiter='\t'); header=next(rows)
        assert header[:7]==['seed','t','j','mark','earlierBoth','U','V'] and len(set(header))==len(header)
        for (p,end,j,k,r),row in zip(md,rows,strict=True):
            u,v=pair(); s=model.vocab[u];w=model.vocab[v]
            assert row[:7]==[str(187270001+p),str(end),str(j),k,str(r),s,w],(p,end,j,k,r,row[:7],s,w)
            uv.append((u,v));vals.append(list(map(float,row[7:])))
    print('sites.tsv exact selection including mark, stricter availability, order, seeds, and UV donors:',len(vals),'records;',len(header),'fields each')
    return dict(zip(header[7:],t.tensor(vals).T,strict=True)),t.tensor(uv)

def rerun(ids,sites,e,uv,tests,panel,tab,log):
    pages,end,j=t.tensor([x[:3] for x in sites]).T
    longer=end>j+1;valid2=t.where(longer)[0]
    modes=['ON','OFF']; checks=set(); size=[]; dirs=[]; seen=[]
    def compare(name,v,idx):
        checks.add(name);chk('TSV coefficients' if '.' not in name else 'TSV probabilities / '+name.split('.')[0][0],v,tab[name][idx])
    def verify_probs(key,v,idx):
        for i,mode in enumerate(modes):
            for k,sym in enumerate(('LF','T')): compare(key+'.'+mode+'.'+sym,v[:,i,k],idx)
    def logodds(p):return (p[...,0]/p[...,1]).log()
    for subset in pages.unique().split(14):
        group=t.where(t.isin(pages,subset))[0];lines=ids[subset,:-1]
        att,rest0,v0,rest1,v1,masked,h,z,gold,copy=contexts(lines)
        for idx in group.split(96):
            seen.extend(idx.tolist()); b=t.searchsorted(subset,pages[idx]);stop=end[idx];where=j[idx]
            a=att[2][b,stop];post=rest1[b,stop]
            alldrop=(a[:,None]@masked[b])[:,0]
            yp=norm(ff(post+mat(alldrop,2,'o'),1))
            verify_probs('allZ',read(yp[:,None],z,lines,b,stop)[:,0],idx)
            for loc in [1,2]:
                take=t.arange(len(idx)) if loc==1 else t.where(longer[idx])[0]
                if not len(take):continue
                rows=idx[take]; pi=b[take]; m=where[take]+loc-1; t0=stop[take]; ar=t.arange(len(rows))
                a0=att[0][pi,m].clone();a1=a[take].clone()
                alpha=a0[ar,m-1]; beta=a1[ar,m]
                compare('a'+str(loc),alpha,rows);compare('beta'+str(loc),beta,rows)
                if loc==2:
                    # exchange the two contextual values, NOT the attention coefficients
                    swapped=v1[pi];swapped[ar,m]=v1[pi,m-1];swapped[ar,m-1]=v1[pi,m]
                    y=post[take]+mat((a1[:,None]@swapped)[:,0],2,'o')
                    verify_probs('2swap',read(norm(ff(y,1))[:,None],z,lines,pi,t0)[:,0],rows)
                a0[ar,m-1]=0.;a1[ar,m]=0.
                left0=a0[:,None]@v0[pi];left1=a1[:,None]@v1[pi]
                def through(newvals,coef,hybrid=False,ref=False):
                    # Hold every untreated term, including the full self pointer key, fixed across donors.
                    vread0=left0+coef[:,None,None]*newvals
                    x=ff(rest0[pi,m,None,:]+mat(vread0,0,'o'),0)
                    vread1=left1+beta[:,None,None]*mat(norm(x),2,'v')
                    y=ff(post[take,None,:]+mat(vread1,2,'o'),1)
                    return read(norm(y),z,lines,pi,t0,hybrid=hybrid,ref=(gold,copy) if ref else None)
                pool=values[[D,N,T]].mean(0)
                data=t.cat((v0[pi,m-1,None],values[[D,N,T]].expand(len(rows),-1,-1),pool.expand(len(rows),1,-1),t.zeros(len(rows),1,len(pool)),values[uv[rows]]),1)
                eq=alpha.new_full(alpha.shape,e)
                for key,c in [('a',alpha),('e',eq)]:
                    p=through(data,c,True,key=='a')
                    for col,code in enumerate([*'ADNTPZUV','NT','TN']):verify_probs(str(loc)+key+code,p[:,col],rows)
                    if loc==1:
                        if key=='a':native=p
                        for r,token in enumerate([D,N,T]):
                            mask=lines[pi,m-1]==token
                            chk('diagonal mark',p[mask,0],p[mask,r+1])
                        if key=='e':chk('deleted regardless of strength',p[:,5],native[:,5])
                if loc==1:
                    # Matched directions, centered and scaled after O but inserted pre-O
                    shifted=t.cat([logodds(through(block[None],eq)) for block in tests.split(16)],1)
                    dirs.append(shifted[:,::2]-shifted[:,1::2])
                    # Exploratory size controls, using linear combinations before O.
                    xyz=mat(pool,0,'o');r=xyz.norm();base=data[:,[1,2,3,6,7]]
                    equalnorm=base*(r/mat(base,0,'o').norm(dim=-1))[...,None]
                    parallel=((vo[[D,N,T]]@xyz)/r.square())[:,None]*pool
                    perp=values[[D,N,T]]-parallel; orthoplus=pool+perp
                    chk('equal norm donor',mat(equalnorm,0,'o').norm(dim=-1),r.expand(len(rows),5))
                    chk('orthogonal donor',mat(perp,0,'o')@xyz,t.zeros(3))
                    alt=t.cat((equalnorm,t.cat((parallel,orthoplus)).expand(len(rows),-1,-1)),1)
                    ab=t.cat((native[:,[1,2,3,6,7,4]],through(alt,alpha)),1)
                    size.append(t.stack((ab.sum(-1)*100,logodds(ab)),3))
    assert seen==list(range(len(sites))) and checks==set(tab)
    for name,y in tab.items():
        if name.startswith('2'):assert t.equal(t.isnan(y),~longer)
        else:assert t.isfinite(y).all()
        if name in ('a2','beta2'):assert (y[~longer]==0.).all()
    print('all TSV numeric fields checked, including second-position NaN/zero padding:',len(tab)*len(pages))
    directions=t.cat(dirs).mean(0)
    for p,res in zip(panel,directions):
        receipt=model.decode(p)+' '+fmt(res)
        assert receipt in log,receipt
    print('Recomputed matched mean pairs both modes',len(directions),'all match printed precision')
    for col,mode in enumerate(modes):
        def L(tag):return (tab['1e'+tag+'.'+mode+'.LF']/tab['1e'+tag+'.'+mode+'.T']).log()
        val=(L('N')-L('T')).mean().abs(); hits=int((directions[:,col].abs()>=val).sum())
        receipt=f'{mode} |N-T|={val:.5f} matched pairs >= {hits}/39'
        assert receipt in log;print(receipt)
    # Supplemental means for all directions.
    measures=t.cat(size).mean(0);d,n,s,u,v,p,*other=measures
    para=measures[11:14];perp=measures[14:17];equal=measures[6:11];base=measures[:3]
    share=(para-perp+base-p)/2
    results={'raw W-P':(u+v)/2-p,'equalLength W-P':equal[-2:].mean(0)-p}
    for name,arr in [('raw',base),('equalLength',equal[:3]),('parallelOnly',para),('perpOnly',perp),('parallelCredit',share),('perpCredit',base-p-share)]:
        results[name+' D-mid']=arr[0]-arr[1:].mean(0)
        results[name+' N-T']=arr[1]-arr[2]
    print('Unscored size control: means, B pp, L nats')
    for i,mode in enumerate(modes):
        for name,vals in results.items():
            line=next(s for s in log.splitlines() if s.startswith(mode+' '+name+' '))
            token=fmt(vals[i]).split();assert line.startswith(mode+' '+name+' '+token[0]+' [') and '| '+token[1]+' [' in line,(token,line)
            print(mode,name,*token)

def run():
    global D,N,T,model,W,values,vo,nonword
    t.set_num_threads(1);t.set_grad_enabled(False);t.set_default_dtype(t.float64)
    before=snapshot();print('D187-v START',json.dumps(before,sort_keys=True))
    assert digest(weights)=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
    assert digest(here/'PREREG.md')=='2759b402f21aa6c3b72729f344e764a4023baf30da6dd0f86566afc650fbb84b'
    out=(src/'output.txt').read_text()
    for f in ['analyze.py','PREREG.md','main.jsonl','calibration.jsonl','sites.tsv','size_control.py','SUPPLEMENT.md',str(weights),str(weights.with_name('config.json')),str(weights.parents[2]/'daughter.py')]:assert before[f] in out,f
    registered=out.split('\nD187 registered log sha256 ')[0]
    sha=hashlib.sha256(registered.encode()).hexdigest();assert sha in out and sha in (src/'SUPPLEMENT.md').read_text()
    print('Main log before supplement',sha,'matches supplement and appended log')
    model=load(threads=1);W=model.W
    assert t.get_num_threads()==1 and model.embed.device.type=='cpu' and model.embed.dtype==t.float64
    print('CPU thread count',t.get_num_threads(),model.embed.dtype,'vocab',len(model.vocab))
    D,N,T=model.encode(MARK);nonword=t.tensor([ch in SIGNS for ch in model.vocab])
    values=mat(norm(model.embed),0,'v');vo=mat(values,0,'o')
    ritual=model.generate('~',80,.85,20261227);assert ritual+'\n'==(src/'poem.txt').read_text() and repr(ritual) in out
    print('Replayed separate stock ritual 20261227',repr(ritual))
    archived=historical()
    texts,cal,small=corpus('calibration',187260001,256)
    e,pair,panel,tests=donors(cal,small)
    new,ids,md=corpus('main',187270001,2048)
    first={s[:80] for s in new};assert len(first)==len(new) and not first.intersection(archived) and not first.intersection(s[:80] for s in texts)
    print('D119 / calibration overlap at first 80 tokens:',len(first.intersection(archived)),len(first.intersection(s[:80] for s in texts)))
    tab,uv=sitefile(md,pair)
    rerun(ids,md,e,uv,tests,panel,tab,out)
    for k,v in sorted(errors.items()):print('Numerical check:',k,'n',count[k],'max error %.9g'%v)
    print('states held: frozen attention except one tested coefficient, fixed pointer keys including self; ON joint, OFF vocabulary, unmasked T=1. L0H0 to L1H0. Matched cells:',sum(count[k] for k in count if k.startswith('TSV probabilities')))
    assert before==snapshot();print('D187-v recomputation PASS, inputs unchanged; weights',digest(weights))
if __name__=='__main__':
    with open('output.txt','w',buffering=1) as f,redirect_stdout(f):run()
    print('Full independent model check completed.')
