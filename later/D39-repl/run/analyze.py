"""D39-repl, from this directory: dispatcher/dpy analyze.py
Own incremental sampling kernel and independent full-page scoring kernel. No imports from old runs.
"""
import sys
sys.dont_write_bytecode = True
import csv, gzip, hashlib, math, os, time, traceback
from pathlib import Path
from collections import defaultdict
from datetime import datetime
import torch
import torch.nn.functional as F
HERE = Path(__file__).resolve().parent
assert Path.cwd() == HERE
sys.path.insert(0, str(HERE.parents[1] / 'tools'))
from common import load, WDIR, Daughter

OLD = HERE.parent/'20261224-wave5-D39'
WEIGHTS = Path(WDIR)/'model.safetensors'
WANT = '7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
PLAN = '13c5721848fc1119b4d3dba744eeef1f8c278447beb1208d972a19a8955758e2'
ORIG = '4628c43c438d353dc3c5309e462df301d657fb9d8f000c8b0a8a59f37ef0f0d3'
OLD_FIRST, OLD_N = 3900001, 2000
FIRST, N = 73952001, 4096
L, B, TOL = 80, 64, 1e-9
SIGN = '~。，？！\n '
START = time.monotonic()
OUT = open('output.txt','w',encoding='utf8',buffering=1)
PROG = open('progress.log','w',encoding='utf8',buffering=1)

def sha(f): return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def log(*a): print(*a,file=OUT,flush=True); print(*a,flush=True)
def progress(*a): print(datetime.now().astimezone().isoformat(timespec='seconds'),f'{time.monotonic()-START:.1f}s',*a,file=PROG,flush=True)
def show(s): return s.replace('\n','⏎').replace(' ','␣')
def require(ok, msg):
    if not ok: raise AssertionError(msg)

def identity(when):
    w, p, code = sha(WEIGHTS), sha('PREREG.md'), sha(__file__)
    log(when,'weights sha256',w,'PREREG.md sha256',p,'analyze.py sha256',code)
    require((w,p)==(WANT,PLAN),'identity mismatch')
    return code

def build(m):
    clusters = defaultdict(list)
    for i,col in enumerate(m.W['descriptors'].T): clusters[tuple(col.tolist())].append(i)
    groups = [ii for ii in clusters.values() if len(ii)>1]
    actual = {frozenset(m.decode(ii)) for ii in groups}
    expected = {frozenset(s) for s in ['~。\n？！','， ','裏裡']}
    log('Identical descriptors:', ' / '.join(show(m.decode(ii)) for ii in groups), 'characters=',sum(map(len,groups)), 'of',len(m.vocab))
    edits = {'D':('descriptors',), 'C':('bias',), 'S':('input.word','output.word'), 'avg':('input.word','output.word')}
    models = {'stock':m}
    for name,keys in edits.items():
        w = {k:t.clone() for k,t in m.W.items()}
        for k in keys:
            if name=='avg':
                for ii in groups: w[k][:,ii] = w[k][:,ii].mean(1,keepdim=True)
            else: w[k].zero_()
        a = Daughter(w, {'config':m.c,'vocab':m.vocab})
        changed = {k for k in w if not torch.equal(a.W[k],m.W[k])}
        require(changed==set(keys), 'wrong edited tensors')
        require(all(a.W[k].data_ptr()!=m.W[k].data_ptr() for k in w),'alias')
        if name!='avg': require(all(not a.W[k].count_nonzero() for k in keys), 'nonzero cut')
        else:
            for k in keys:
                for ii in groups: require(torch.equal(a.W[k][:,ii],a.W[k][:,ii[:1]].expand(-1,len(ii))), 'unequal twin')
        models[name]=a
        log('memory edit',name,','.join(sorted(changed)), 'only; disjoint from stock')
    return models,actual==expected

# Fast generation only. For each head, write the delayed half of the key directly
# into the NEXT time cell. No dense attention over queries already generated.
def write_batch(m,seeds,temp):
    w=m.W; b=len(seeds); d=m.c['width']; h=d//2; vocab=m.c['vocab']
    rngs=[torch.Generator(device='cpu').manual_seed(i) for i in seeds]
    text=torch.zeros((b,L+1),dtype=torch.long)
    names=[f'layers.{l}.heads.{j}' for l in range(2) for j in range(2)]+['pointer']
    qkv={n:torch.cat([w[n+'.'+r] for r in ('qk' if n=='pointer' else 'qkv')]).T.contiguous() for n in names}
    keys={n:w['bias'].new_zeros((b,L+1,d)) for n in names}
    vals={n:w['bias'].new_empty((b,L,d)) for n in names[:-1]}
    def normalize(x): return x*torch.rsqrt((x*x).mean(1,keepdim=True)+1e-6)
    def lookup(n,j,u,t):
        proj=(u @ qkv[n]).split(d,dim=1)
        bank=keys[n]
        bank[:,t,h:]=proj[1][:,h:]; bank[:,t+1,:h]=proj[1][:,:h]
        score=torch.bmm(bank[:,:t+1],proj[0].unsqueeze(-1)).squeeze(-1)/math.sqrt(d) + w[f'position.{j}'][t,:t+1]
        if n=='pointer': return score
        vals[n][:,t]=proj[2]
        read=torch.bmm(score.softmax(1).unsqueeze(1),vals[n][:,:t+1]).squeeze(1)
        return F.linear(read,w[n+'.o'])
    for t in range(L):
        x=m.embed[text[:,t]]
        for l in range(2):
            u=normalize(x)
            x=x+(lookup(names[2*l],0,u,t)+lookup(names[2*l+1],1,u,t))
            x=x+F.linear(F.relu(F.linear(normalize(x),w[f'layers.{l}.first'])),w[f'layers.{l}.second'])
        u=normalize(x)
        joint=torch.cat([F.linear(u,m.unembed,w['bias'][t]), lookup('pointer',2,u,t)],1).softmax(1)
        p=joint[:,:vocab].contiguous()
        p.scatter_add_(1,text[:,:t+1],joint[:,vocab:])
        p[:,1]=0
        prob=(p.log()/temp).softmax(1)
        text[:,t+1]=torch.cat([torch.multinomial(row,1,generator=g) for row,g in zip(prob.unbind(),rngs)])
    return text

def generate(m,start,n,temp,tag):
    progress('begin generation',tag)
    parts=[]
    for k in range(0,n,B):
        batch=write_batch(m,range(start+k,start+min(k+B,n)),temp)
        if not k:
            for i in range(2):
                control=m.generate('~',L,temperature=temp,seed=start+i)
                require(control==m.decode(batch[i].tolist()), f'{tag} incremental != stock at {start+i}')
            log(tag,'stock generate exact 2/2; first seeds',start,start+1)
        parts.append(batch)
        if k%512==0: progress(tag,'written',k+len(batch),'of',n)
    page=torch.cat(parts,0)
    require(page.shape==(n,L+1) and not (page==1).any() and not page[:,0].any(),'unexpected page')
    strings=[m.decode(row) for row in page.tolist()]
    encoded=''.join(s.replace('\n','⏎')+'\n' for s in strings).encode()
    dest=Path(tag+'.txt.gz'); dest.write_bytes(gzip.compress(encoded,mtime=0))
    log(tag,'prompt=~ T=%.2f'%temp, 'seeds',f'{start}..{start+n-1}',f'{n} poems x {L} = {n*L} draws; uncompressed sha256',hashlib.sha256(encoded).hexdigest())
    progress('finished generation',tag)
    return page

def archive(m,tag,label,page):
    ref=OLD/f'corpus-{label}.txt.gz'; reference=gzip.decompress(ref.read_bytes())
    ours=gzip.decompress(Path(tag+'.txt.gz').read_bytes())
    def parse(b): return [s.replace('⏎','\n').replace('␣',' ') for s in b.decode().splitlines()]
    a,b=parse(reference),parse(ours)
    require(len(a)==len(b)==OLD_N and all(len(t)==L+1 for t in a+b), 'archive framing')
    require(all(m.encode(s)==t for s,t in zip(b,page.tolist())), 'our serialization')
    bad=[i for i in range(len(a)) if a[i]!=b[i]]
    nbad=sum(x!=y for s,t in zip(a,b) for x,y in zip(s,t))
    log(tag,ref.name,'file sha256',sha(ref),'raw uncompressed bytes equal',reference==ours,'decoded poem matches',f'{len(a)-len(bad)}/{len(a)}','token differences',nbad)
    if bad:
        for i in bad[:3]:
            official=m.generate('~',L,temperature=.85,seed=OLD_FIRST+i)
            log('discrepancy',OLD_FIRST+i,'first char index',next(j for j,(u,v) in enumerate(zip(a[i],b[i])) if u!=v),'stock matches fast',official==b[i], 'stock matches archived',official==a[i])
            require(official==b[i], 'writer mismatch, rerun with corrected kernel')
    return not bad

# Distinct reader for phase 2. Build embedding and vocabulary response from the
# tensor factors; score two half dot-products at different displacements. Two
# separate softmaxes are combined by the log-partition difference, including
# the entire page's repeated ids. Never uses the model's _scores or forward.
def independent(m,ids):
    w=m.W; d=w['input.word'].shape[0]; t=ids.size(1); cut=d//2
    emb=w['input.meaning'] @ w['descriptors'] + w['input.word']
    x=emb.T[ids]
    mask=torch.ones(t,t,dtype=torch.bool).triu(1)
    def unit(z): return z/torch.sqrt(torch.sum(z*z,dim=2,keepdim=True)/d + 1e-6)
    def affinities(z,key,slot):
        q1,q2=F.linear(z,w[key+'.q']).split(cut,-1)
        k1,k2=F.linear(z,w[key+'.k']).split(cut,-1)
        delayed=F.pad(q1 @ k1[:,:-1].transpose(1,2),(1,0))
        scores=(delayed+q2 @ k2.transpose(1,2))*(d**-.5)+w['position.'+str(slot)][:t,:t]
        return scores.masked_fill(mask,-torch.inf)
    for l in (0,1):
        key=f'layers.{l}.'; z=unit(x)
        reads=[]
        for j in (0,1):
            name=key+'heads.'+str(j)
            att=affinities(z,name,j).softmax(-1)
            reads.append(F.linear(att @ F.linear(z,w[name+'.v']),w[name+'.o']))
        x=x+sum(reads)
        x=x+F.linear(F.relu(F.linear(unit(x),w[key+'first'])),w[key+'second'])
    z=unit(x)
    words=z @ w['output.word'] + (z @ w['output.meaning']) @ w['descriptors'] + w['bias'][:t]
    positions=affinities(z,'pointer',2)
    page=torch.sigmoid(positions.logsumexp(-1,keepdim=True)-words.logsumexp(-1,keepdim=True))
    vocab=words.softmax(-1)*(1-page)
    vocab.scatter_add_(-1,ids[:,None,:].expand(-1,t,-1),positions.softmax(-1)*page)
    return vocab.log()

def validate(models,sample,tag):
    ids=sample[:3,:-1]
    for k,m in models.items():
        ref=m.forward(ids); mine=independent(m,ids)
        err=float((ref-mine).abs().max()); norm=float((mine.exp().sum(-1)-1).abs().max())
        log(tag,'independent vs stock',k,'max |ΔlnP|',f'{err:.4g}','max mass error',f'{norm:.4g}','positions',ids.numel())
        require(err<TOL and norm<1e-12,'reader failure')

def label(hurt):
    best,which=hurt.max(-1)
    order=hurt.sort(-1).values
    which[order[...,2]-order[...,1]<=TOL]=4
    which[best<=0]=3
    return which

def read_block(models,page,phase):
    x=page[:,:-1]; y=page[:,1:]; m=models['stock']
    fn=(lambda a:a.forward(x)) if phase=='anchor' else (lambda a:independent(a,x))
    lp=fn(m); ds,cs,ss=(fn(models[a]) for a in ['D','C','S'])
    def sel(arr,ids=y): return arr.gather(-1,ids.unsqueeze(-1)).squeeze(-1)
    loss=torch.stack([sel(lp)-sel(alt) for alt in (ds,cs,ss)],-1)
    which=label(loss)
    average=sel(lp)-sel(fn(models['avg']))
    allowed=lp.clone(); allowed[...,1]=-torch.inf
    top=allowed.argmax(-1)
    # D wins if its removal gives the lowest probability and is harmful.
    winner_d=(ds<lp)&(torch.minimum(cs,ss)-ds>TOL)
    require(torch.equal(sel(winner_d),which==0),'D indicator disagreement')
    raw={'D':which==0,'C':which==1,'S':which==2,'none':which==3,'tie':which==4,
         'argmaxD':sel(winner_d,top), 'topmatch':y==top, 'hurt_D':loss[:,:,0],
         'hurt_C':loss[:,:,1],'hurt_S':loss[:,:,2],'avg_cost':average}
    tilde=(y==m.id['~']); nl=(y==m.id['\n'])
    mark=torch.isin(y,torch.tensor(m.encode(SIGN)))
    time_idx=torch.arange(L)
    place=1+time_idx-torch.where(x==0,time_idx,0).cummax(1).values
    love=(y==m.id['愛'])|(y==m.id['你'])
    for key,mask in {'open':place==1,'late':place>=6,'love':love,'other':~love,'tilde':tilde,'nl':nl,'sign':mark,'word':~mark}.items():
        raw[key]=mask; raw[key+'_S']=mask&(which==2); raw[key+'_D']=mask&(which==0)
    raw['tilde_avg']=average*tilde; raw['nl_avg']=average*nl
    raw['after_open_C']=(place==1)&(which==1)
    if phase!='anchor':
        require(len(page)==B,'control block')
        unrelated=y.roll(1,0)
        mismatch=torch.stack([sel(lp,unrelated)-sel(a,unrelated) for a in (ds,cs,ss)],-1)
        shifted=label(mismatch)
        require(torch.equal(sel(winner_d,unrelated),shifted==0),'shift indicator')
        for i,k in enumerate(('D','C','S','none','tie')): raw['shift'+k]=shifted==i
        raw['shift_hurt']=mismatch[...,0]
        raw['shift_same']=unrelated==y
        for temp,name in [(.85,'E85'),(.5,'E50')]:
            raw[name]=((allowed/temp).softmax(-1)*winner_d).sum(-1)
    agg={k:v.sum(1) for k,v in raw.items()}
    return agg,which.byte(),loss,average

def pair_counts(m,page):
    return ((page[:,:-1]==m.id['愛'])&(page[:,1:]==m.id['你'])).sum(1)

def measure(models,pages,phase,first,noc=None):
    validate(models,pages,phase)
    buffers=defaultdict(list); labels=[]; losses=[]; avg=[]
    for k in range(0,len(pages),B):
        block,l,h,a=read_block(models,pages[k:k+B],phase)
        for name,v in block.items(): buffers[name].append(v)
        labels.append(l); losses.append(h); avg.append(a)
        if k%512==0: progress(phase,'scored',k+len(l),'of',len(pages))
    z={key:torch.cat(arr) for key,arr in buffers.items()}
    z['aini']=pair_counts(models['stock'],pages)
    if noc is not None: z['aini_Coff']=pair_counts(models['stock'],noc)
    require(torch.all(sum(z[k] for k in ['D','C','S','none','tie'])==L),'partition failure')
    with open(phase+'-poems.tsv','w',newline='',encoding='utf8') as f:
        table=csv.writer(f,delimiter='\t',lineterminator='\n'); table.writerow(['seed',*z])
        table.writerows(zip(range(first,first+len(pages)),*(v.tolist() for v in z.values())))
    torch.save(dict(tokens=pages.short(),labels=torch.cat(labels),hurt_DCS=torch.cat(losses),avg_cost=torch.cat(avg)),phase+'-steps.pt')
    progress(phase,'saved TSV and step audit')
    return z

def summary(z,phase):
    n=len(z['D']); size=n*L
    c={k:v.sum().item() for k,v in z.items()}
    log('\n'+phase, 'N',n,'tokens',size,'T1 threshold 50.0%; T2/T3 threshold 1.5')
    for k in ['D','C','S','none','tie']:
        log(k,c[k],f'{100*c[k]/size:.6f}% ({100*c[k]/size:.1f}%)')
    for k in ('open','late','love','other','tilde','nl','sign','word'):
        log(k,c[k], 'S',c[k+'_S'],f'{100*c[k+"_S"]/c[k]:.4f}% ({100*c[k+"_S"]/c[k]:.1f}%)','D',c[k+'_D'],f'{100*c[k+"_D"]/c[k]:.4f}% ({100*c[k+"_D"]/c[k]:.1f}%)')
    log('opening C',c['after_open_C'],f'{100*c["after_open_C"]/c["open"]:.4f}%','signs hold',f'{100*c["sign_S"]/c["S"]:.1f}%','of S')
    for k in ('D','C','S'):
        log('mean hurt',k,f'{c["hurt_"+k]/size:+.7f}',f'({c["hurt_"+k]/size:+.3f})','nats')
    for k in ('tilde','nl'):
        log('avg twin cost on',k,f'{c[k+"_avg"]/c[k]:+.6f}',f'({c[k+"_avg"]/c[k]:+.3f})','nats')
    log('D at masked argmax',c['argmaxD'],f'{100*c["argmaxD"]/size:.4f}% ({100*c["argmaxD"]/size:.1f}%)','match emitted',f'{100*c["topmatch"]/size:.4f}%')
    t2=c['open_S']/c['open']/(c['late_S']/c['late']); t3=c['love_S']/c['love']/(c['other_S']/c['other'])
    log('T2',f'{t2:.6f} ({t2:.2f})','T3',f'{t3:.6f} ({t3:.2f})')
    for k in ('aini','aini_Coff'):
        if k in c: log('free 愛你',k, c[k], '/',n, '=',f'{c[k]/n:.6f}',f'({c[k]/n:.3f})','per poem')
    if 'aini_Coff' in c: log('free 愛你 reduction',f'{100*(1-c["aini_Coff"]/c["aini"]):.4f}%')
    return c,t2,t3

def decision(checks,desc):
    for name,b in checks.items(): log(desc,name,'PASS' if b else 'FAIL')
    log(desc,'checks',f'{sum(bool(v) for v in checks.values())}/{len(checks)}')
    return all(checks.values())

def phase1(models,duplicates):
    log('\nPHASE 1 — replicate D39 anchor from weights, then compare text. Stock reader.')
    pages=generate(models['stock'],OLD_FIRST,OLD_N,.85,'anchor-stock')
    off=generate(models['C'],OLD_FIRST,OLD_N,.85,'anchor-noC')
    textok=archive(models['stock'],'anchor-stock','intact',pages)
    offok=archive(models['C'],'anchor-noC','census',off)
    z=measure(models,pages,'anchor',OLD_FIRST,off)
    c,t2,t3=summary(z,'anchor')
    checks={'exact stock text':textok,'exact noC text':offok,'identical descriptor sets':duplicates,
            'ties=0':c['tie']==0,'T2=0.67':f'{t2:.2f}'=='0.67','T3=0.05':f'{t3:.2f}'=='0.05',
            'twin cost +2.707':f'{c["tilde_avg"]/c["tilde"]:.3f}'=='2.707'}
    for k,target in [('D','48.5'),('C','34.2'),('S','15.5'),('none','1.9')]:
        checks[k+'='+target+'%']=f'{100*c[k]/(L*OLD_N):.1f}'==target
    for k,target in [('open',9187),('late',116388),('love',14705),('tilde',7269),('nl',3589)]:
        checks[k+'='+str(target)]=c[k]==target
    for k,target in [('tilde','89.3'),('nl','81.5')]:
        checks[k+' S='+target+'%']=f'{100*c[k+"_S"]/c[k]:.1f}'==target
    for k,target in [('aini','1.509'),('aini_Coff','0.003')]: checks[k+'='+target]=f'{c[k]/OLD_N:.3f}'==target
    ok=decision(checks,'ANCHOR')
    log('PHASE 1 ANCHOR', 'PASS' if ok else 'FAIL')
    return z,ok

def power(z):
    log('\nPOWER — cluster bootstrap shifted means; calibration on anchor only, 10000 replicates; seed 39177')
    g=torch.Generator().manual_seed(39177); baseline=z['D'].double()*(100/L)
    ok=False
    for n in (40,N):
        means=torch.cat([baseline[torch.randint(len(baseline),(100,n),generator=g)].mean(1) for _ in range(100)])
        e=means-baseline.mean(); lo,hi=torch.quantile(e,e.new_tensor([.025,.975]))
        log('n',n,'error pp',f'[{lo:+.5f}, {hi:+.5f}]','SE',f'{e.std():.5f}')
        rates={}
        for center in (48.5,50.,51.5):
            lower=float((e+center<50+lo).double().mean()); upper=float((e+center>50+hi).double().mean())
            log('n',n,'center',f'{center:.1f}%','classify below',f'{lower:.4f}','above',f'{upper:.4f}','undecided',f'{1-lower-upper:.4f}')
            rates[center]=(lower,upper)
        if n==N: ok=rates[48.5][0]>=.90 and rates[51.5][1]>=.90 and rates[50.][0]<=.05
    log('POWER gate', 'PASS' if ok else 'FAIL')
    return ok

def draws(z,g,keys):
    # Whole-poem bootstrap sums: keep paired rows intact, ratios calculated after pooling.
    a=torch.stack([z[k] for k in keys],1).double()
    n=len(a); result=[a.sum(0,keepdim=True)]
    for _ in range(80):
        rows=torch.randint(n,(50,n),generator=g); offsets=torch.arange(50)[:,None]*n
        freq=torch.bincount((rows+offsets).ravel(),minlength=50*n).reshape(50,n).double()
        result.append(freq @ a)
    return dict(zip(keys,torch.cat(result).T))

def interval(name,x,digits=4):
    v,lo,hi=float(x[0]),*torch.quantile(x[1:],x.new_tensor([.025,.975])).tolist()
    log(name,f'{v:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]')
    return v,lo,hi

def phase2(models,powerok):
    log('\nPHASE 2 — fresh seeds, own gate-factorized reader. 95% percentile intervals, 4000 draws, seed 39025.')
    pages=generate(models['stock'],FIRST,N,.85,'fresh-stock')
    off=generate(models['C'],FIRST,N,.85,'fresh-noC')
    z=measure(models,pages,'fresh',FIRST,off); c,t2,t3=summary(z,'fresh')
    g=torch.Generator().manual_seed(39025); a=draws(z,g,list(z)); size=N*L
    log('\nFresh primary, percentages or ratios; differences in percentage points (pp)')
    scores={k:interval(k+' %',100*a[k]/size) for k in ('D','C','S','none')}
    dc=interval('D minus C pp',100*(a['D']-a['C'])/size)
    ds=interval('D minus S pp',100*(a['D']-a['S'])/size)
    test2=interval('T2 open/late',a['open_S']/a['open']/(a['late_S']/a['late']))
    test3=interval('T3 愛+你/other',a['love_S']/a['love']/(a['other_S']/a['other']))
    original=[scores['D'][0]>=50, test2[0]>=1.5 and test2[1]>1, test3[0]>=1.5 and test3[1]>1]
    log('D39 T1/T2/T3',*(bool(x) for x in original),'passes',f'{sum(original)}/3')
    for name in ('tilde','nl','sign','word'): interval(name+' self %',100*a[name+'_S']/a[name])
    interval('S fraction in signs %',100*a['sign_S']/a['S'])
    interval('word dictionary %',100*a['word_D']/a['word'])
    interval('tilde twin cost nats',a['tilde_avg']/a['tilde'])
    interval('free stock 愛你/poem',a['aini']/N,6); interval('free noC 愛你/poem',a['aini_Coff']/N,6)
    interval('free 愛你 reduction %',100*(1-a['aini_Coff']/a['aini']))
    order=c['D']>c['C']>c['S'] and c['D']<size/2
    checks={'D>C>S, below 50.0%':order,'D upper <50.0%':scores['D'][2]<50,'D>C lower':dc[1]>0,'D>S lower':ds[1]>0,
            'T2 upper <1':test2[2]<1, 'T3 upper <1':test3[2]<1,
            'tilde S within 4 pp':abs(100*c['tilde_S']/c['tilde']-89.3)<=4,
            'newline S within 4 pp':abs(100*c['nl_S']/c['nl']-81.5)<=4,
            'tilde twin cost >2':c['tilde_avg']/c['tilde']>2,
            'free 愛你 reduction >95%':c['aini_Coff']<.05*c['aini'], 'adequate power':powerok}
    for k,ref in zip('DCS',[48.5,34.2,15.5]): checks[k+' within 1 pp']=abs(scores[k][0]-ref)<=1
    ok=decision(checks,'REPLICATION')
    verdict='REPLICATED' if ok else ('PARTIALLY' if order else 'FAILED')
    log('Primary replication decision (pending final gates)',verdict)
    log('\nControl: unrelated targets, rotated one poem within each 64 at each step, unchanged marginals')
    # Full flipped-target partitions recomputed from the stored candidate probabilities in read_block.
    totals=[z['shift'+k].sum().item() for k in ('D','C','S','none','tie')]
    require(sum(totals)==size,'shift partition')
    log('shifted D C S nobody ties %',*[f'{100*v/size:.4f}' for v in totals])
    log('shifted rank and nonmajority alone pass',bool(size/2>totals[0]>totals[1]>totals[2]), 'coincident labels (same character) %',f'{100*c["shift_same"]/size:.4f}')
    block={k:z[k].reshape(-1,B).sum(1) for k in ['D','shiftD','hurt_D','shift_hurt']}
    b=draws(block,g,list(block)); diff=interval('real minus shifted D pp (block bootstrap)',100*(b['D']-b['shiftD'])/size)
    costdiff=interval('real minus shifted D hurt nats (block bootstrap)',(b['hurt_D']-b['shift_hurt'])/size)
    log('mean shifted D hurt nats',f'{c["shift_hurt"]/size:+.5f}')
    log('specificity (not replication gate)', 'PASS' if diff[0]>=5 and diff[1]>0 and costdiff[0]>0 else 'FAIL')
    log('\nTarget choice: on T=0.85 histories, expectation sums all permitted candidates. Same raw ablations.')
    tm=interval('argmax D %',100*a['argmaxD']/size)
    standard=interval('expected D %, T=0.85 on stock',100*a['E85']/size)
    realized=interval('realized minus expected pp',100*(a['D']-a['E85'])/size)
    interval('argmax minus expected stock pp',100*(a['argmaxD']-a['E85'])/size)
    interval('expected D %, T=0.50 on stock',100*a['E50']/size)
    log('draw calibration within 0.5 pp',abs(realized[0])<=.5,'argmax >50 and expected stock <50',tm[0]>50>standard[0])
    log('\nTemperature secondary, paired seeds: T=0.50 free')
    cold=generate(models['stock'],FIRST,N,.50,'cold-stock')
    w=measure(models,cold,'cold',FIRST); summary(w,'cold')
    data={'choice':z['E50']-z['E85'],'history':w['E50']-z['E50'],'total':w['E50']-z['E85'],
          'coldE':w['E50'],'coldD':w['D'],'observed_change':w['D']-z['D']}
    pairs=draws(data,g,list(data))
    require(torch.allclose(pairs['choice']+pairs['history'],pairs['total'],rtol=0,atol=1e-7),'decomposition')
    for k,arr in pairs.items(): interval(k+(' %' if k in ['coldE','coldD'] else ' pp'),100*arr/size)
    log('choice + history = total expected shift; maximum bootstrap gap pp',f'{100*torch.abs(pairs["choice"]+pairs["history"]-pairs["total"]).max()/size:.3g}')
    return verdict

@torch.inference_mode()
def main():
    log('D39-repl daughter-eim1 runner-astra',HERE.name,'original',OLD.name,datetime.now().astimezone().isoformat())
    fingerprint=identity('start')
    log('original D39 published output sha256',sha(OLD/'output.txt'))
    require(sha(OLD/'output.txt')==ORIG,'published targets changed')
    log('daughter.py',sha(Path(WDIR).parents[1]/'daughter.py'),'config.json',sha(Path(WDIR)/'config.json'))
    m=load(threads=1)
    log('CPU torch',torch.__version__,'threads',torch.get_num_threads(),'nice',os.nice(0),'dtype',m.embed.dtype)
    log('Deviation before model run: NumPy unavailable at import; torch.Generator instead of default_rng, unchanged seeds and procedure (deviations.md).')
    require(m.id['~']==0 and m.id['＊']==1 and m.embed.device.type=='cpu' and torch.get_num_threads()==1 and m.embed.dtype==torch.float64,'settings')
    models,duplicates=build(m)
    z,ok=phase1(models,duplicates)
    if ok: verdict=phase2(models,power(z))
    else: verdict='FAILED'; log('Anchor failed. No Phase 2 credit or run.')
    poem=m.generate('~',80,temperature=.85,seed=20261225)
    Path('poem.txt').write_text(poem+'\n',encoding='utf8')
    log('Stock poem seed 20261225 T=0.85',show(poem))
    again=load(threads=1)
    require(all(torch.equal(m.W[k],again.W[k]) for k in m.W),'stock memory changed')
    log('unchanged in-memory stock vs fresh load',len(m.W),'tensors')
    require(fingerprint==identity('end'),'code changed during run')
    log('VERDICT',verdict,'elapsed seconds',f'{time.monotonic()-START:.1f}')
    progress('complete',verdict)

if __name__=='__main__':
    try: main()
    except BaseException:
        traceback.print_exc(file=OUT); OUT.flush(); progress('interrupted, see output.txt')
        log('interrupted weights sha256',sha(WEIGHTS),'prereg sha256',sha('PREREG.md'))
        raise
