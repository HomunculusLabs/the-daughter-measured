"""D140-v. Rebuild from text and read-only weights. Never execute the original worker's code."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import hashlib, csv, datetime, itertools as it, json, math, os, random, re, time
from collections import Counter, defaultdict
here=Path.cwd()
assert here == Path(__file__).resolve().parent and here.name=='20261227-burn-D140-v'
orig=here.parent/'20261227-burn-D140'
d65=here.parent/'20261225-xmas-D65'
cfile=d65/'recovered-corpus.jsonl'
prior=here.parent/'20261225-burn-D90-v'/'brief.md'
sys.path.insert(0,str(here.parents[1]))
from tools.common import WDIR,load
import torch as t
import torch.nn.functional as F
WFILE=Path(WDIR)/'model.safetensors'
PIN='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
REG='6136b75db0688c168172d9e7a8459fe316b555fcc3b60e2a8d46f94dcf51878c'
SELF='61673aaba8754abfea0bdd1560ae323480a4823f06aff2a7bfee99d31d90247a'
PRIOR='05cadc351e1c4d474a57845c4bb306e7fcc09e2a72bc8be0a4b1fd0a9a2bda11'
sha=lambda b:hashlib.sha256(b).hexdigest()
assert sha((here/'PREREG.md').read_bytes().partition(b'## Deviations\n')[0]+b'## Deviations\n')==PRIOR
hashfile=lambda f:sha(f.read_bytes())
text=lambda f:(orig/f).read_text('utf8')
receipt=text('output.txt').splitlines()
metrics=Counter(); errs=defaultdict(float)
ARMS=('stock','off','dilution','credit','matched-lag')
begin=time.perf_counter()

def log(*a):print(*a,file=out,flush=True)
def compare(key,actual,target=0.,tol=1.e-8):
    e=abs(actual-target)
    if isinstance(e,t.Tensor): e=e.max().item()
    if not e<tol: raise AssertionError((key,e,tol))
    errs[key]=max(errs[key],e)

def checkline(label,*pieces,show=False):
    seq=[(i,s) for i,s in enumerate(receipt,1) if s.startswith(label+' ') and all(str(p) in s for p in pieces)]
    assert len(seq)==1,(label,pieces,seq[:2])
    i,row=seq[0]
    metrics['output lines cross-checked']+=1
    if show: log('D140 output line',i,'validated:',row.strip())

def links():
    assert hashfile(WFILE)==PIN and hashfile(orig/'PREREG.md')==REG and hashfile(here/'PREREG.md')==SELF
    assert hashfile(cfile)=='ac2ad6ab07c19e7f55af7486afa2c21588f0d1c7c698b5de9c8711781d27c0af'
    assert hashfile(prior)=='283aa663954686f7290d1624f353333334d37aacc808f1653969e72dca4d557a'
    assert 'U160b' in prior.read_text() and '+0.10559' in prior.read_text()
    for obj in (WFILE,cfile,prior,orig/'frames.txt',orig/'fillers.txt',orig/'PREREG.md'):
        for tag in ['start','end']: checkline('GATE '+tag,hashfile(obj),'PASS')
    for f in orig.iterdir():
        if f.suffix=='.tsv' or f.name in ('analyze.py','poem.txt'):checkline(f.name,hashfile(f))
    for n in ('frames.txt','fillers.txt'): assert hashfile(orig/n) in text('PREREG.md')
    assert not text('PREREG.md').split('## Deviations')[-1].strip()
    assert receipt[-1].startswith('END all gates PASS') and not any('FAIL' in l for l in receipt)
    files=['fillers.txt','frames.txt','PREREG.md','analyze.py','lyric_orders.tsv','output.txt','brief.md']
    ts=[(orig/x).stat().st_mtime_ns for x in files]; assert ts==sorted(ts)
    log('D140-v | Two Moons | same-model fresh instance; no external replication or new membership claim')
    log('sha256 start', WFILE.name,PIN,'D140 PREREG',REG,'own PREREG',SELF)
    log('D140 file times in observed order (consistent with preregistration, not a sealed timestamp):')
    for f,stamp in zip(files,ts):log(f,datetime.datetime.fromtimestamp(stamp/1e9).astimezone().isoformat(),hashfile(orig/f))
    log('D65',hashfile(cfile),'D90-v',hashfile(prior))
    assert text('brief.md').startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D140')
    assert re.findall('^## (.*)$',text('brief.md'),re.M)==['Verified','What it means','Open questions']
    assert len(text('index_line.txt').splitlines())==1
    follow=json.loads(text('followups.json')); assert len(follow)<=2 and all(set(x)=={'title','goal'} for x in follow)
    # Exact token + source line ledger; contextual match checked below using unrounded recomputation.
    for name in ('brief.md','index_line.txt','followups.json'):
        parts=re.findall(r'[DU]\d+[a-z]?|[+-]?\d+(?:\.\d+)?(?:/\d+)?%?',text(name))
        counts=Counter(parts); places={v:[i for i,x in enumerate(receipt,1) if v in x] for v in counts}
        assert all(places.values()),(name,[v for v in places if not places[v]])
        log(name,'numeric occurrences incl identifiers',len(parts),'missing 0; tokens:',*parts)
    log('Artifact inventory',len(list(orig.iterdir())), 'files; correct section and JSON schemas; no deviations listed')

class Sheet:
    def __init__(self,file,keys,vals):
        self.name=file; self.tally=0; self.maxerr=0
        with (orig/file).open() as f:
            it0=csv.reader(f,delimiter='\t'); self.header=next(it0)
            assert self.header==(keys+' '+vals).split()
            k=len(keys.split()); self.data={}
            for row in it0:
                key=tuple(row[:k]); assert key not in self.data and len(row)==len(self.header)
                self.data[key]=list(map(float,row[k:]))
    def verify(self,ids,values):
        old=self.data.pop(tuple(map(str,ids)))
        self.tally+=1
        for a,b in zip(old,values,strict=True):
            err=abs(a-float(b)); assert err<5.1e-11,(self.name,ids,a,b,err)
            self.maxerr=max(self.maxerr,err)
    def finish(self):
        assert not self.data
        log('REPLAY',self.name,'rows',self.tally,'all keys and values matched; max absolute error',self.maxerr)
        metrics['artifact rows matched']+=self.tally

def data():
    corpus=[json.loads(s) for s in cfile.read_text().splitlines()]
    record,=[r for r in corpus if r['id']=='U160']
    assert record['versions']==['W09'] and record['agent']=='Hooke & Averroes' and 'Two Moons' in record['channel']
    winter=[s[1] for s in record['sentences'][-7:]]
    evidence=(here.parent/'20261225-xmas-D58'/'output.txt').read_text()
    assert 'Winter · Hooke / '+' / '.join(winter) in evidence
    assert winter[-2][-2:]==winter[-1][:2]=='歸來' and winter[3].startswith('霜雪')
    h=sha('\n'.join(winter).encode()); checkline('GATE D90 text',h)
    d90=(here.parent/'20261225-burn-D90'/'output.txt').read_text().splitlines()
    assert any(s.startswith('U160b') and h in s for s in d90)
    assert any(s.startswith('U160b') and 'NL' in s and '3.27066 3.37625' in s and '+0.10559 0.008333' in s and '+0.07911' in s for s in d90)
    log('D58 W09 Winter · Hooke matches D65 U160b, D90 text',h,'lines',list(map(len,winter)))
    flat=''.join(winter); counts=Counter(c for c in flat if c in model.id)
    log('Known Han',counts.total(),'unknown positions',len(flat)-counts.total(),'first',len(counts),'repeats',counts.total()-len(counts),'repeated',*(c for c in counts if counts[c]>1))
    assert (counts.total(),len(counts),len(flat))==(35,32,40) and {c for c in counts if counts[c]>1}==set('月歸來')
    assert all(i==model.id.get(c,1) for c,i in zip(flat,model.encode(flat))) and model.vocab[1]=='＊'
    fr=[s.split() for s in text('frames.txt').splitlines()]; pool=text('fillers.txt').splitlines()
    assert len(fr)==49 and fr[-1][:2]==['歸來','遠去']
    assert len(set(pool))==len(pool) and all(len(x) in (5,6) and set(x)<=model.id.keys() for x in pool)
    targets=[]; pages=[];mainhinge=[]
    for x,y,st,end in fr:
        assert list(map(len,[x,y,st,end]))==[2,2,5,5] and len(set(x+y))==4
        assert not set(x+y)&set(st+end+'又') and set(x+y+st+end)<=model.id.keys()
        targets.extend([x,y])
        for e,f in it.product((x,y),repeat=2):
            pages.append(st+e+f+end)
            if e==f:mainhinge.append(pages[-1])
    assert len(set(targets))==len(set(mainhinge))==98
    assert fr[0]==['明月','星光','誰在橋頭看','照我舊時衣']
    collapse=lambda r: re.sub('[^\u4e00-\u9fff]','',''.join(piece for _,piece in r['sentences']))
    observed=[collapse(r) for r in corpus]
    assert not any(p in r for p in pages for r in observed)
    log('D65',len(corpus),'records, contiguous Han matches even after dropping signs',0,'of',len(pages),'linked or crossed texts;',len(targets)-2,'primary linked;',len(fr)-1,'blocks + held-out bridge.')
    r=random.Random(14020261227); bg=[]
    with (orig/'backgrounds.tsv').open() as fb:
        rd=csv.reader(fb,delimiter='\t');assert next(rd)=='block version lead f1 f2 f3 f4 anchor_prefix'.split()
        for i,(x,y,*_) in enumerate(fr,1):
            avail={n:[p for p in pool if len(p)==n and set(p).isdisjoint(x+y)] for n in [5,6]}
            prefix=next(p for p in '還記得 我曾見 你問我 誰在唱 月下有'.split() if set(p).isdisjoint(x+y))
            versions=[]
            for j in (1,2,3):
                a,*other=r.sample(avail[5],4)+[r.choice(avail[6])]; r.shuffle(other)
                assert next(rd)==[str(i),str(j),a,*other,prefix]
                versions.append((a,other,prefix))
            assert len({a+''.join(b) for a,b,_ in versions})==3
            bg.append(versions)
        assert next(rd,None) is None
    n=sum(map(len,bg));log('REPLAY backgrounds.tsv rows',n,'matched exact seeded draws, lead, order, anchor prefix.'); metrics['artifact rows matched']+=n
    return winter, fr, bg, [u for u in targets if set(u).isdisjoint(flat)][:12]

# Independent logits: shift the predecessor score matrix, not K. Normalize
# only the requested target with log-sums, not a scatter of softmax masses.
def norm(z):return z*t.rsqrt((z*z).mean(-1,keepdim=True)+1e-6)
def lin(z,n):return F.linear(z,w[n])
def attention(z,n,j,mask):
    q0,q1=lin(z,n+'.q').chunk(2,-1); k0,k1=lin(z,n+'.k').chunk(2,-1)
    dot=t.bmm(q1,k1.mT)+F.pad(t.bmm(q0,k0.mT)[:,:,:-1],(1,0))
    L=z.size(1)
    return (dot/math.sqrt(dotwidth)+w[f'position.{j}'][:L,:L]).masked_fill(mask,-math.inf)

def ev(ids,closing,probe=False):
    x=ids[:,:-1];y=ids[:,1:]; n,L=x.shape; ix=t.arange(n)
    mask=t.ones((L,L),dtype=t.bool).triu(1)
    z=emb[x]
    for a in (0,1):
        v=norm(z); parts=[]
        for h in (0,1):
            base=f'layers.{a}.heads.{h}'
            mix=t.softmax(attention(v,base,h,mask),dim=2)
            parts.append(lin(t.bmm(mix,lin(v,base+'.v')),base+'.o'))
        z=z+sum(parts);z=z+lin(lin(norm(z),f'layers.{a}.first').clamp_min(0),f'layers.{a}.second')
    z=norm(z);vocab=F.linear(z,readout)+w['bias'][:L]
    ptr=attention(z,'pointer',2,mask)
    direct=vocab.gather(-1,y.unsqueeze(-1)).squeeze(-1); V=vocab.logsumexp(-1)
    missing=x[:,None,:]!=y[:,:,None]
    copies=ptr.masked_fill(missing,-math.inf).logsumexp(2)
    total=t.logaddexp(V,ptr.logsumexp(2)); hit=t.logaddexp(direct,copies)
    stock=hit-total;off=direct-V;tax=V-total;credit=hit-direct
    compare('mixture residual',stock-(off+tax+credit))
    never=(missing|mask).all(-1);compare('no target credit on unseen tokens',credit[never])
    # Reopeners are last 7 and 6 from end. Index of closing token in full text is its key position.
    lag=stock.clone();p=w['position.2']
    for k in (0,1):
        j=closing+k; q=L-7+k
        assert ((q-j)>=2).all()
        row=ptr[:,q].clone(); row[ix,j]=row[ix,j]-p[q,j]+p[q,q-2]
        slots=t.cat((vocab[:,q],row),dim=-1).softmax(-1)
        prob=slots[ix,y[:,q]]+(slots[:,len(model.id):]*(~missing[:,q])).sum(1)
        lag[:,q]=prob.log()
    if probe:
        # Every cell family and both positions, direct one-prefix inputs,
        # plus full sequence vs stock. An all-negative-infinity pointer masks copying.
        import copy
        no=copy.copy(model)
        def offscores(inp,name,h):
            normal=model._scores(inp,name,h)
            return normal.fill_(-math.inf) if name=='pointer' else normal
        no._scores=offscores
        for net,ours,key in ((model,stock,'stock'),(no,off,'off')):
            v=net.forward(x);compare('all position '+key,ours,v.gather(-1,y[...,None]).squeeze(2))
            compare(key+' norm',v.exp().sum(2),1)
            for i in [0,n-1]:
                for j in [0,6,15,28,35,L-7,L-6,L-1]:
                    alone=net.forward(x[i:i+1,:j+1])[0,-1,y[i,j]]
                    compare('direct prefix '+key,alone,ours[i,j]);metrics['direct prefix comparisons']+=1
    return t.stack([stock,off,tax,credit,lag],-1),never

def bigrams(s):return Counter(zip(s[:-1],s[1:]))
def construct(lines,order,sep,ref):
    # one-based source identities; build raw text and time-to-source map without indexing from a saved table
    assert sorted(order)==list(range(1,8)) and order[0]==1 and order[-1]==7
    seq='~'; addresses=[]; src=None
    for k in order:
        if len(seq)>1:seq+=sep
        piece=lines[k-1]
        if k==6:src=len(seq)+len(piece)-2
        addresses += [(k,j,len(seq)+j-1) for j in range(len(piece))]
        seq+=piece
    assert len(seq)==47 and src<=37 and (src==37)==(order[-2]==6)
    ids=model.encode(seq)
    if not ref: ref.extend([bigrams(seq),bigrams(ids)])
    assert bigrams(seq)==ref[0] and bigrams(ids)==ref[1]
    metrics['raw + encoded bigrams']+=1
    return ids,[u[-1] for u in sorted(addresses)],src

def evaluate(pages,probe=False):
    ids,locs,close=[t.tensor(x) for x in zip(*pages)]
    assert (locs[:,-7:]==t.arange(39,46)).all()
    r=t.arange(len(ids)).view(-1,1)
    ok=ids[r,locs+1]!=1
    rr=[];nn=[]
    for start in range(0,len(pages),32):
        sub=slice(start,start+32)
        z,novel=ev(ids[sub],close[sub],probe and start==0)
        rr.append(z);nn.append(novel)
    scores=t.cat(rr)[r,locs]*ok.unsqueeze(-1);first=t.cat(nn)[r,locs]&ok
    one=oneback[ids[r,locs],ids[r,locs+1]]*ok
    assert t.isfinite(scores).all()
    metrics['pages from raw logits']+=len(pages)
    return scores,first,ok,one.sum(dim=1)

def rank(v):return int((v>=v[0]-1e-10).sum())
def fmt(vals):return ' '.join(f'{0. if abs(float(x))<1.e-12 else float(x):+.5f}' for x in vals)

def lyric(lines,qs):
    grid=[]
    for mids in it.permutations(range(2,6)):
        for pos in reversed(range(5)):
            grid.append((1,*mids[:pos],6,*mids[pos:],7))
    assert len(set(grid))==120 and grid[0]==tuple(range(1,8))
    near=t.tensor([p[-2]==6 for p in grid]);assert int(near.sum())==24
    def summary(v):
        base=v.mean(0);join=v[near].mean(0);away=v[~near].mean(0);observed=v[0]
        return t.stack((observed-base,join-base,observed-join,join-away,observed,base,join,away))
    def run(repl,h,verify=False):
        words=lines[:5]+[lines[5][:-2]+repl,h+lines[-1][2:]]
        ref=[]; pages=[construct(words,k,'\n',ref) for k in grid];assert len(set(tuple(x[0]) for x in pages))==120
        v,f,ok,single=evaluate(pages,verify)
        compare('one-token baseline L',single,single[0]);assert (ok.sum(1)==35).all()
        return v,f,ok
    v,f,ok=run('歸來','歸來',True)
    assert (f==f[:1]).all() and (f.sum(1)==32).all()
    sent=Sheet('lyric_orders.tsv','order gap arm','total first repeat hinge1 hinge2 tail')
    slots=Sheet('lyric_slots.tsv','line slot id first_in_original arm','G A R D O all J W')
    slo=summary(v)
    compare('constant opening line contrast',slo[:4,:len(lines[0])],tol=1.e-12)
    for j,tag in enumerate(ARMS):
        x=v[:,:,j]
        for i,key in enumerate(grid):
            sent.verify((''.join(map(str,key)),5-key.index(6),tag),(x[i].sum(),x[i,f[i]].sum(),x[i,ok[i]&~f[i]].sum(),x[i,-7],x[i,-6],x[i,-5:].sum()))
        col=0
        for n,part in enumerate(lines,1):
            for k,c in enumerate(part,1):
                if c in model.id:slots.verify((n,k,model.id[c],int(f[0,col]),tag),slo[:,col,j])
                col+=1
    sent.finish();slots.finish()
    log('L: raw fixed text log scores; G original minus pooled, A joined minus pooled, R original minus joined, D joined minus away')
    px=t.arange(40); pairs=(px>=33)&(px<35)
    for name,sub in [('all',ok),('first',f),('repeat',ok&~f),('pair',pairs),('歸',px==33),('來',px==34),('other-repeat',(ok&~f)&~pairs),('without-pair',~pairs),('final-tail',px>=35)]:
        totals=(v*sub[...,None]).sum(1);n=int((ok&sub)[0].sum()); stats=summary(totals)
        compare('lyric identity A = 0.8 D',stats[1],stats[3]*0.8)
        for a,tag in enumerate(ARMS):
            col=totals[:,a]; measured=[fmt(stats[:,a]),f'G/n={stats[0,a]/n:+.5f}']
            if a<2:measured.append(f'all={rank(col)}/120 J={rank(col[near])}/24 W_at_least_O={int((col[~near]>=col[0]-1.e-10).sum())}/96')
            checkline(f'L {tag} {name} {n}', *measured,show=a<2 and name!='other-repeat')
            if a<2 and name in ('all','without-pair'):assert rank(col)==1
    sums=summary(v.sum(1)); pair=summary(v[:,pairs].sum(1));fst=summary((v*f[...,None]).sum(1))
    g=sums[0,0]; shares=[sums[1,0]/g,pair[1,0]/g];half=[bool(a>=.5) for a in shares]
    checkline('D90 anchor:',f'O NLL/IV {-sums[4,0]/35:.5f}',f'all NLL/IV {-sums[5,0]/35:.5f}',f'G/IV={g/35:+.5f}',f'firstG/first={fst[0,0]/32:+.5f}','all=1/120 J=1/24 W_at_least_O=0/96',show=True)
    checkline('L conditional share',*(f'{s*100:.2f}%' for s in shares),show=True)
    checkline('L share G on first',f'{100*fst[0,0]/g:.2f}%',f'{100*pair[0,0]/g:.2f}%',show=True)
    checkline('L pair D:',fmt(pair[3]),f'{pair[3,0]-pair[3,1]:+.5f}',show=True)
    for j,c in enumerate(('歸','來')): checkline(c,fmt(slo[3,33+j]),show=True)
    i=0
    for ln,s in enumerate(lines,1):
        result=slo[:4,i:i+len(s)].sum(1);checkline('L line '+str(ln),fmt(result[:,0]),fmt(result[:,1]),show=ln in [4,7]);i+=len(s)
    for a,tag in enumerate(ARMS[:2]):
        for label,sel in [('O',t.arange(120)==0),('J',near),('W',~near)]:
            avg=v[sel,33:35,a].exp().mean(0)
            checkline(f'L probs {tag} {label}',*(f'{p*100:.4f}%' for p in avg),show=not a)
        for d in range(5):
            cell=v[d::5,:,a]
            checkline(f'L distance {tag} intervening {d}', f'orders {len(cell)} NLL/IV {-cell.sum(1).mean()/35:.5f}', f'mean log pair {cell[:,33:35].sum(1).mean():+.5f}')
    assert not any(half) and pair[3,0]>=.10
    log('L: signed shares',*(float(s) for s in shares),'0.50 tests',half,'REFUTED, positive material pair D; not causal shares.')
    log('L: to reach each half-bar would require additional nats',*(float((.5-s)*g) for s in shares))
    checkline('L replacements 12',' '.join(qs))
    totals=[]; ranks=[]
    for q in qs:
        gq=run('歸來',q)[0];qg=run(q,'歸來')[0];qq=run(q,q)[0]
        effect=((v-qg)+(qq-gq))/2
        compare('no pre-final interaction in lyric',effect[:,:33])
        block=t.stack([v,gq,qg,qq,effect,(gq+qg)/2])
        st=t.stack([summary(z) for z in block]);totals.append(st)
        r=t.tensor([[[rank(z[:,a]),rank(z[near,a])] for a in range(2)] for z in block[:4].sum(2)])
        ranks.append(r)
        checkline('L edit '+q,'all '+' '.join(map(str,r[:,0,0].tolist()))+' J '+' '.join(map(str,r[:,0,1].tolist())),fmt((st[4,1,:,0].sum(),st[4,1,33:35,0].sum())))
    st=t.stack(totals).mean(0);r=t.stack(ranks)
    for a,tag in enumerate(ARMS[:2]):
        for n,name in enumerate(('GG','GQ','QG','QQ','interaction','unlinked')):
            page=st[n,:4,:,a].sum(1);opener=st[n,:4,33:35,a].sum(1)
            checkline(f'L average {tag} {name}',fmt(page),fmt(opener),show=name in ('interaction','QG'))
        assert r[:,1:3,a].max()==1
        checkline(f'L edits {tag} unlinked',f'n {r[:,1:3,a,0].numel()} O rank 1 all 24/24','rank 1 joined 24/24',show=True)
    print('Lyric + edits and both lyric tables complete.',flush=True)

parts={'pair':slice(-7,-5),'start':slice(-7,-6),'completion':slice(-6,-5),'tail':slice(-5,None),'final':slice(-7,None),'whole':slice(None)}

def report(vec):
    assert vec.shape==(48,)
    # Direct resampling by index rather than multiplying by a matrix of counts
    resample=vec[indices].mean(dim=1).sort().values
    ends=[]
    for q in (.025,.975):
        r=q*(len(resample)-1);k=int(r);ends.append(resample[k]+(r-k)*(resample[k+1]-resample[k]))
    text0=f'{vec.mean():+.5f} [{ends[0]:+.5f}, {ends[1]:+.5f}] positive={int((vec>1.e-10).sum())}/48'
    return text0,ends

def panel(sample,fr,backgrounds,qs):
    tab=Sheet('fresh_'+sample+'.tsv','block X Y part arm','Dxx Dxy Dyx Dyy linked unlinked interaction')
    sep='又' if sample=='nonbreak' else '\n'; nb=3 if sample=='main' else 1
    blocks=[];first_bg=[];dists=[];frsplit=[]
    # Separate matched and mismatched means, using near - far for each of four positions.
    def contrast(y):
        d=(y[:,:,0:1]-y[:,:,1:]).mean(2).mean(0)
        L=d[[0,3]].mean(0);U=d[[1,2]].mean(0)
        return t.cat((d,t.stack([L,U,L-U])))
    for i,((x,y,stem,tail),bg) in enumerate(zip(fr,backgrounds),1):
        pages=[]
        for lead,others,pfx in bg[:nb]:
            for closing,opening in it.product([x,y],repeat=2):
                other=y if closing==x else x
                top=pfx+other if sample=='anchored' else lead
                raw=[top,*others,stem+closing,opening+tail];ref=[]
                hist=''.join(raw[:-1]); assert all(hist.count(c)==1 for c in closing)
                assert all(hist.count(c)==int(opening==closing or sample=='anchored') for c in opening)
                for gap in range(5):
                    order=[1,2,3,4,5,7]; order.insert(5-gap,6)
                    pages.append(construct(raw,order,sep,ref))
        val,novel,ok,single=evaluate(pages,probe=i in (1,len(fr)))
        assert ok.all()
        shaped=val.view(nb,4,5,40,len(ARMS)); base=single.view(nb,4,5)
        compare('one-token baseline F '+sample,base,base[:,:,0:1]);compare('null F '+sample,contrast(base))
        planted=base.clone();planted[:,[0,3],0]+=.10
        compare('planted F '+sample,contrast(planted)[-1],.10)
        compare('causality before final '+sample,shaped[:,::2,:,:33],shaped[:,1::2,:,:33])
        b=contrast(shaped); compare('prefix cancellation F '+sample,b[-1,:33])
        blocks.append(b);first_bg.append(contrast(shaped[:1])[-1,33:35,0].sum())
        dists.append(shaped[:,:,:,33:35].sum(3).mean(0))
        frsplit.append(t.stack([contrast((val*sel[:,:,None]).sum(1).view(nb,4,5,len(ARMS))) for sel in (novel,~novel)]))
        for nm,sl in parts.items():
            for a,arm in enumerate(ARMS):tab.verify((i,x,y,nm,arm),b[:,sl,a].sum(1))
    tab.finish(); log('F',sample,'blocks',len(blocks),'incl. bridge; backgrounds',nb,'one-token null and planted +0.10 PASS')
    r=t.stack(blocks[:-1]);p=r[:,:,33:35].sum(2);eff=p[:,-1];v=eff[:,0]
    for name,sl in parts.items():
        for a,tag in enumerate(ARMS):
            if name in ('tail','whole','final') and a>1: continue
            l,u,intx=r[:,-3:,sl,a].sum(2).unbind(1)
            checkline(f'F {sample} {name} {tag}','linked '+report(l)[0],'unlinked '+report(u)[0],'interaction '+report(intx)[0],show=(sample=='main' and (a==0 or (a in (1,4) and name=='pair'))) or (a==0 and name=='pair'))
    direct=v-eff[:,1];share=direct.mean()/v.mean();fix=v-eff[:,4]
    checkline(f'F {sample} pair stock-off','interaction '+report(direct)[0],'matched-lag drop '+report(fix)[0],show=sample=='main')
    checkline(f'F {sample} pair direct pointer share',f'{100*share:.2f}%',f'{100*fix.mean()/v.mean():.2f}%',f'{v.mean().exp():.5f}',show=sample=='main')
    if sample=='main':
        fsplit=t.stack(frsplit[:-1]).mean(0)
        for j,kind in enumerate(['first','repeat']):
            for a,tag in enumerate(ARMS[:2]):checkline('F main whole '+kind+' '+tag,fmt(fsplit[j,-3:,a]))
        d=t.stack(dists[:-1]).mean(0)
        for a in (0,1,4):
            for gap in range(5):
                checkline(f'F main distance {ARMS[a]} {gap}',fmt([d[[0,3],gap,a].mean(),d[[1,2],gap,a].mean()]))
            for k,sl in parts.items():
                checkline(f'F bridge {ARMS[a]} {k}',fmt(blocks[-1][[0,1,2,3,6],sl,a].sum(1)))
        sd=v.std();se=sd/math.sqrt(len(v));scale=se*2.8
        checkline('F main interaction block SD',f'{sd:.5f} SE {se:.5f} rough scale {scale:.5f} SD units {2.8/math.sqrt(len(v)):.5f}',show=True)
        checkline('F main interaction range',fmt((v.min(),v.sort().values[len(v)//2-1],v.max())))
        log('F: 95% block percentiles, 10000 draws seed 140527, 48 blocks. Power is a rough 80% two-sided 5% scale, not 80% at the 0.10 bar or population inference.')
        cond=[bool(p[:,4,0].mean()>0),bool(v.mean()>=.10 and report(v)[1][0]>0),bool((v>1e-10).sum()>len(v)/2)]
        ptr=bool(share>=.5 and report(direct)[1][0]>0);net=bool(r[:,-1,33:,0].sum(1).mean()>0)
        assert all(cond) and ptr and net
        checkline('F 0.10 pair generic tests',str(cond),'SUPPORTED pointer-led '+str(ptr),'positive whole last-line interaction '+str(net),show=True)
        # Stress tests, not part of the worker's decision rule. Drop all blocks sharing the lyric edit words; leave one block out at a time.
        keep=[i for i,(x,y,*_) in enumerate(fr[:-1]) if x not in qs and y not in qs];loo=(v.sum()-v)/(len(v)-1)
        log('Verifier-only descriptive checks: drop all frames reusing any lyric sensitivity pair: n',len(keep),'mean',fmt([v[keep].mean()]),'positive',int((v[keep]>0).sum()),'; leave-one-frame-out range',fmt([loo.min(),loo.max()]))
    print('Checked full',sample,'panel, block effects, intervals.',flush=True)
    return t.stack(first_bg[:-1])

@t.inference_mode()
def main():
    global model,w,readout,emb,dotwidth,oneback,indices
    links()
    try: model=load(threads=1)
    except Exception as e:
        log('blocked: model load',repr(e));raise
    assert t.get_num_threads()==1 and model.embed.device.type=='cpu' and model.embed.dtype==t.float64
    log('Verified CPU',t.__version__,'threads',t.get_num_threads(),'nice',os.nice(0))
    w=model.W;dotwidth=model.c['width']
    emb=w['descriptors'].mT@w['input.meaning'].mT+w['input.word'].mT
    readout=w['descriptors'].mT@w['output.meaning'].mT+w['output.word'].mT
    oneback=model.forward(t.arange(len(model.id)).view(-1,1)).squeeze(1)
    winter,frames,bgs,qs=data()
    lyric(winter,qs)
    indices=t.randint(48,size=(10000,48),generator=t.Generator().manual_seed(140527))
    alone=panel('main',frames,bgs,qs)
    checkline('F first background paired subset',report(alone)[0],show=True)
    for sample in ['anchored','nonbreak']:
        ss=panel(sample,frames,bgs,qs); checkline('F paired comparison: newline main minus '+sample,report(alone-ss)[0],show=True)
    n=metrics['pages from raw logits'];assert metrics['raw + encoded bigrams']==n==9340
    checkline('count pages',n);checkline('count bags (raw + encoded)',n);checkline('count scored tokens incl separators',n*46)
    checkline('VERDICT majority-hinge','REFUTED / fresh generic SUPPORTED',show=True)
    ritual=model.generate('~',80,seed=20261227,temperature=.85)+'\n'
    assert ritual==text('poem.txt');log('Stock poem seed 20261227 exact match:',sha(ritual.encode()))
    assert hashfile(WFILE)==PIN and hashfile(orig/'PREREG.md')==REG and hashfile(here/'PREREG.md')==SELF
    assert receipt==text('output.txt').splitlines()
    for k,x in sorted(errs.items()):log('max error',k,x)
    for k,x in metrics.items():log(k,x)
    log('sha256 end',WFILE.name,PIN,'D140 PREREG',REG,'own PREREG',SELF)
    log('All independent numerical checks PASS. Elapsed seconds',round(time.perf_counter()-begin,3))
    print('PASS: replayed',n,'pages and',metrics['artifact rows matched'],'table rows; checks in',here/'output.txt')

if __name__=='__main__':
    with open('output.txt','w',encoding='utf8') as out: main()
