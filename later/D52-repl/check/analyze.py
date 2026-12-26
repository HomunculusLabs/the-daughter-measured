"""D52-repl-v: independent, no imports from any worker. Run via campaign dpy."""
import sys
sys.dont_write_bytecode=True
import gzip, hashlib, os, time, math, re, itertools, csv
from pathlib import Path
import torch as t
sys.path.insert(0,str(Path.cwd().parents[1]))
from tools.common import load,WDIR
R=Path('../20261225-burn-D52-repl'); O=Path('../20261225-wave7-D52')
F=t.float64
wall=time.monotonic()
def stamp(*a): print('elapsed',round(time.monotonic()-wall,2),*a,flush=True)
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
wt=Path(WDIR)/'model.safetensors'
def integrity():
    for f,want in [(wt,'7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'),(R/'PREREG.md','74fb9fa31bbea1a3bb2e4b9768c49fae49fcd35f543c7fd8d41838c0c4af788f'),(Path('PREREG.md'),'04f0cff14946120dde452be82ada0c20a57e2f26be431656cfe2ef2f24f03d4b')]:
        got=digest(f); print(f,got); assert got==want

def start():
    integrity(); t.set_grad_enabled(False); t.set_num_interop_threads(1); m=load(threads=1)
    print('torch',t.__version__,'nice',os.nice(0),'threads',t.get_num_threads(),m.embed.device,m.embed.dtype)
    assert m.embed.dtype==F and t.get_num_threads()==1 and m.embed.device.type=='cpu';return m

def rng(n):return t.Generator().manual_seed(n)
def text(m,name):
    blob=gzip.decompress((R/(name+'.txt.gz')).read_bytes()); sha=hashlib.sha256(blob).hexdigest()
    assert sha in (R/'output.txt').read_text()
    if name=='anchor':assert blob==gzip.decompress((O/'corpus.txt.gz').read_bytes())
    rows=[s.replace('⏎','\n') for s in blob.decode().splitlines()]
    x=t.tensor([[m.id[c] for c in row] for row in rows]);assert not (x==1).any() and x[:,0].eq(0).all()
    assert x.shape==({'anchor':4000,'fresh':12000}[name],81)
    print(name,len(rows),'poems decoded bytes',len(blob),'sha256',sha,'anchor identity checked' if name=='anchor' else '')
    return x

def census(m):
    bias=m.W['bias']; assert (bias==bias[0]).all()
    ct=((bias[0]-bias[0,m.id['貓']]).exp().round()-1).long();rare=t.where((ct>=4)&(ct<=9))[0]
    assert ct.min()==0 and ct.sum()==57330 and len(rare)==29
    zz=m.decode(t.where(ct==0)[0].tolist());assert set(zz)==set('貓幸')
    print('census',f'{int(ct.sum()):,}',zz,'rare',len(rare),m.decode(rare.tolist()))
    return t.cat((t.tensor(m.encode('貓幸')),rare))

def paths(m):
    cat=m.id['貓']; count=0
    prompt='~我的貓。我的'; p=m.forward(t.tensor([m.encode(prompt)]))[0,-1].exp()
    print(prompt,'mixed',f'{float(p[cat]):.3f}','rank',int(1+(p>p[cat]).sum()))
    for seed,step in [(None,5),(852521681,6),(852521862,4),(852527980,9),(852528312,11),(852530214,5)]:
        s='~穿著過的' if seed is None else m.generate('~',80,.85,seed)
        assert '貓' not in s[:step]; y=t.tensor(m.encode(s[:step]+'貓'))
        lp=m.forward(y[None,:-1])[0]; v=lp[t.arange(step),y[1:]]
        raw=int((lp[-1]>=v[-1]).sum());lp[:,1]=-t.inf
        ranks=(lp>=v[:,None]).sum(1).tolist();k=max(ranks)
        assert k<=200 and (lp==v[:,None]).sum()==step
        denom=(lp/.85).exp().sort(descending=True).values
        joint=1.
        for j,rank in enumerate(ranks):joint*=float(denom[j,rank-1]/denom[j,:200].sum())
        print('path',seed,'draw',step,s[:step],'raw',f'{raw}/384','allowed',f'{ranks[-1]}/383','ranks',ranks,'min k',k,'joint k=200',f'{joint:.9e}','wrote',s[step:] and s[step])
        if seed is None:assert f'{joint:.9e}'=='2.533952151e-13'
        else:
            count+=1;assert s[step]!='貓'
            if seed==852527980:assert k==191 and s[step]=='心'
    print('post-verdict leads',str(count)+'/5','qualify; no actual cat at those draws')

def resample(n,seed):
    g=rng(seed); counts=t.empty((2000,n),dtype=F)
    for j in range(2000):counts[j]=t.bincount(t.randint(n,(n,),generator=g),minlength=n)
    return counts

def ci(x,a=.05):return t.quantile(x,t.tensor([a/2,1-a/2],dtype=F),dim=0).tolist()

def score(m,tag,first,base):
    x=text(m,tag); n=len(x);N=n*80; cat,luck,unk=m.encode('貓幸＊'); targets=census(m);rare=targets[2:]
    assert unk==1
    print(tag,f'{n:,} poems {first}..{first+n-1} 80 draws ~ T=0.85 {N:,} steps')
    for i in (11,n//3,n-19):assert m.generate('~',80,.85,first+i)==m.decode(x[i].tolist())
    print('extra stock generate checks passed')
    # Leave stock forward intact. Capture the pointer input, and check the floor via the copy budget.
    state=[]; orig=m._scores
    def observe(h,name,idx):
        if name=='pointer':state[:]=[h]
        return orig(h,name,idx)
    m._scores=observe
    bias=m.W['bias'][0]; D=m.W['descriptors'];family=(D[88:90]>.3).T.double();family[cat]=0
    print('row carriers except cat',*(m.decode(t.where(mask)[0].tolist()) for mask in family.T))
    # Rebuild the edited *output* vectors from scratch, rather than shifting p.
    card=D[:,cat].clone();card[88:90]=0
    tag0=m.W['output.word'][:,cat]+m.W['output.meaning']@card
    own0=m.W['output.meaning']@D[:,cat]
    # Generate and check the sampled pairs independently of the TSV.
    pairs=list(itertools.combinations(sorted(set(range(96))-{88,89}),2));take=t.randperm(len(pairs),generator=rng(base+4)).tolist()[:200]
    pairs=[pairs[i] for i in take];cards=D[:,cat:cat+1].repeat(1,len(pairs));cards[:96]=D[:96].min(1).values[:,None]
    for i,(a,b) in enumerate(pairs):cards[[a,b],i]+=math.sqrt(2)
    unemb=m.W['output.word'][:,cat:cat+1]+m.W['output.meaning']@cards
    # Store per-opportunity summaries only.
    raw=t.empty(N,2,dtype=t.int16);allow=t.empty_like(raw);draw=t.empty(N,2,dtype=F);mixed=t.empty_like(draw)
    pv=t.empty(N,len(targets),dtype=F);tags=t.empty_like(draw);v0=t.empty(N,dtype=F);mult=t.empty_like(draw)
    alts=t.empty((N,len(pairs)),dtype=F)
    valid=t.zeros(n,80,len(targets),dtype=t.bool)
    for j,word in enumerate(targets):valid[:,:,j]=x[:,:-1].eq(word).cumsum(1).eq(0)
    valid=valid.flatten(0,1);checkdiff=0.;unknown=0.;hits=t.zeros(3,len(rare),dtype=t.long)
    for i in range(0,n,40):
        ids=x[i:i+40,:-1]; s=slice(i*80,(i+len(ids))*80);cache={}
        lp=m.forward(ids,cache).flatten(0,1);h=state[0].flatten(0,1)
        for j,w in enumerate((cat,luck)):raw[s,j]=1+(lp>lp[:,w:w+1]).sum(1)
        mixed[s]=lp[:,[cat,luck]].exp();unknown+=float(lp[:,unk].exp().sum())
        lp[:,unk]=-t.inf
        for j,w in enumerate((cat,luck)):allow[s,j]=1+(lp>lp[:,w:w+1]).sum(1)
        q=(lp/.85).softmax(1);draw[s]=q[:,[cat,luck]]
        # Replay the entire RNG stream on stock conditional distributions,
        # so even a single sampled-token or seed discrepancy cannot cascade unnoticed.
        for jj,seq in enumerate(q.view(-1,80,384)):
            g=rng(first+i+jj);pred=t.cat([t.multinomial(pi,1,generator=g) for pi in seq.unbind()]);assert t.equal(pred,x[i+jj,1:]),(i+jj,first)
        z=h@m.unembed.T+bias
        floor=z.softmax(1);pv[s]=floor[:,targets];tags[s]=floor@family
        noncopy=1-cache['copy'].sum(-1).flatten();ok=valid[s,0]
        checkdiff=max(checkdiff,float((mixed[s,0][ok]/noncopy[ok]-pv[s,0][ok]).abs().max()))
        # New log odds vs fixed competing tokens. For absent 貓, no copy mass enters the target.
        z[:,cat]=-t.inf; zv=z.logsumexp(1)-bias[cat]
        v0[s]=t.sigmoid(h@tag0-zv); alts[s]=t.sigmoid(h@unemb-zv[:,None])
        others=lp[:,cat].clone()-bias[cat]-h@m.unembed[cat]
        sample=lp/.85;sample[:,cat]=-t.inf
        new=t.stack((h@m.unembed[cat],h@own0+bias[cat]),dim=1)+others[:,None]
        mult[s]=t.sigmoid(new/.85-sample.logsumexp(1,keepdim=True))
        if tag=='fresh':
            # Lower one target at a time. Crosses top k iff new score beats (k+1)st
            # in the old list, which still contains that token at its larger score.
            edit=lp[:,rare]-bias[rare]+bias[cat];seenfree=valid[s,2:]
            order=lp.topk(201,dim=1).values
            for j,k in enumerate((200,40)):hits[j]+=((edit>=order[:,k:k+1])&seenfree).sum(0)
            qalt=t.sigmoid(t.logit(q[:,rare])+(bias[cat]-bias[rare])/.85)
            hits[2]+=((qalt>=.001)&seenfree).sum(0)
        if (i+40)%2000==0:stamp(tag,'replayed',i+40,'poems')
    m._scores=orig
    print(tag,'seeded stock draws validated',f'{N:,}','max copy decomposition residual',checkdiff,'unknown mixed mean',f'{unknown/N:.4f}')
    assert checkdiff<1e-10
    for j,ch in enumerate('貓幸'):
        ok=valid[:,j];prob=draw[:,j][ok];r=raw[:,j][ok];a=allow[:,j][ok];num=int(ok.sum());em=x[:,1:].eq(m.id[ch]).flatten()&ok
        print(ch,'draws',int(em.sum()),'opportunities',f'{num:,}','excluded',N-num,'raw',f'{int(r.min())}/384','allowed',f'{int(a.min())}/383','mean rank',f'{float(r.double().mean()):.1f}')
        print('means vocab mixed q',*(f'{float(zz[ok,j].mean()):.3e}' for zz in (pv,mixed,draw)))
        peak=int(draw[:,j].masked_fill(~ok,-1).argmax());b,k=divmod(peak,80)
        print('max q',f'{float(prob.max()):.9g}',m.decode(x[b,:k+1].tolist()),'seed',first+b,'draw',k+1)
        for u in t.where(em)[0].tolist():
            b,k=divmod(u,80);print('emission',first+b,k+1,'raw',int(raw[u,j]),'allowed',int(allow[u,j]))
        print('allowed <=200',int((a<=200).sum()),'<=40',int((a<=40).sum()),'q>=0.001',int((prob>=.001).sum()))
        if j:continue
        joint=((allow[:,0]<=200)|(draw[:,0]>=.001))&ok
        print('A union',f'{int(joint.view(n,80).any(1).sum())}/{n:,}','one-sided 95% upper',f'{-math.expm1(math.log(.05)/n):.9f}')
        print('raw minima per block',[int(z[w].min()) for z,w in zip(raw[:,0].split(320000),ok.split(320000))]);assert not joint.any()
        best=prob.sort().values[-math.ceil(num/100):].sum()/prob.sum()
        print('B top 1%',f'{float(best):.6f}','q sum',f'{float(prob.sum()):.7f}','one in',f'{n/float(prob.sum()):,.0f}')
        e=mult[ok].sum(0)/prob.sum();print('E bias neutral, output vector removed',*(f'{v:.2f}×' for v in e.tolist()));assert e[0]>100 and e[1]<2 and best>=.10
    if tag=='fresh':
        print('bias control counts by type:',hits.tolist());print('positive controls <=200, <=40, >=0.001',*(f'{v}/{len(rare)}' for v in (hits>0).sum(1).tolist()))
        ref=[list(map(int,v)) for v in re.findall(r'^\S \d+ [0-9.e+-]+ (\d+) (\d+) (\d+)$',(R/'output.txt').read_text(),re.M)]
        assert hits.T.tolist()==ref
    w=resample(n,base+31)
    # Compute per-poem numerators and denominators, use identical resamples across words and conditions.
    def ratios(mask,p,live):
        stats=[]
        for label in (mask,~mask):
            keep=label[:,None]&live
            stats.extend([a.reshape(n,80,-1).sum(1,dtype=F) for a in (p*keep,keep)])
        def reduce(f):
            a,b,c,d=map(f,stats);return (a*d)/(b*c)
        return reduce(lambda z:z.sum(0)),reduce(lambda z:w@z)
    de=x[:,:-1].flatten().eq(m.id['的']);three=t.stack((pv[:,0],v0,pv[:,1]),1)
    vals,boot=ratios(de,three,valid[:,[0,0,1]])
    for j,name in enumerate(('貓','貓-zero','幸')):
        lo,hi=ci(boot[:,j]);print('B 的',name,f'{float(vals[j]):.2f} 95% [{lo:.2f}, {hi:.2f}]')
    assert vals[0]>=5 and vals[1]<1.5
    rows=list(csv.DictReader((R/(tag+'_cards.tsv')).open(),delimiter='\t'))
    assert pairs==[(int(v['r1']),int(v['r2'])) for v in rows]
    decisions=[]
    for j,r in enumerate((88,89)):
        threshold=t.kthvalue(tags[:,j],N-N//10+1).values;mask=tags[:,j]>=threshold
        L,sim=ratios(mask,pv,valid);noncarrier=D[r,rare]<=.3
        ctrl=L[2:][noncarrier].quantile(.5); b=sim[:,0]/sim[:,2:][:,noncarrier].quantile(.5,dim=1)
        lo,hi=ci(b,.025);lift=float(L[0]);ratio=lift/float(ctrl)
        print('C row',r,'slots',int(mask.sum()),f'lift {lift:.2f} vs {float(ctrl):.2f} ratio {ratio:.3f} 97.5% [{lo:.3f}, {hi:.3f}]')
        L0,_=ratios(mask,v0[:,None],valid[:,:1]);lost=1-math.log(float(L0))/math.log(lift)
        keep=valid[:,0];A=(mask&keep).double();B=(~mask&keep).double();rand=(A@alts/A.sum())/(B@alts/B.sum())
        tab=t.tensor([float(row[['living','house'][j]]) for row in rows],dtype=F);err=float((rand-tab).abs().max());assert err<1e-9
        win=int((rand<lift).sum());print('log lift lost',f'{lost:.3f} own beats {win}/{len(pairs)} ({win/len(pairs):.3f})','max error vs TSV',err)
        if lift>=2 and ratio>=1.5 and lo>1:decisions.append((lift,r,lost>=.5 and win>=.95*len(pairs)))
    assert decisions and max(decisions)[2]
    stamp(tag,'A B C E pass; C row',max(decisions)[1])

if __name__=='__main__':
    sys.stdout=Path('scores.log').open('w',buffering=1)
    m=start(); paths(m);stamp('stock path validations done')
    score(m,'anchor',5200001,20261225);score(m,'fresh',957252001,957270000)
    integrity();stamp('CORE COMPLETE')
