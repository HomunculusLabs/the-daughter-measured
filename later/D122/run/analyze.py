"""D122. Run from this directory with campaign dpy analyze.py. No weight writes."""
import sys
sys.dont_write_bytecode = True
import csv, hashlib, itertools, json, math, os, random, re, time
from collections import defaultdict
from pathlib import Path
import torch as t
sys.path.insert(0, str(Path.cwd().parents[1] / 'tools'))
from common import load, WDIR

t.set_grad_enabled(False)
t.set_default_dtype(t.float64)
START = time.monotonic()
PAGES = Path('../20261225-burn-D75-v/bare.json')
WEIGHTS = Path(WDIR) / 'model.safetensors'
EXPECTED = '7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
CONFIG = Path(WDIR) / 'config.json'
SEP = '~。\n？！ ，＊'
MARK = {'N':'\n','T':'~'}
H = 'layers.1.heads.1'
R = 256
BOOT = 4000
WIDTH = 128
SCALE = math.sqrt(WIDTH)
errors = defaultdict(float)
checked = defaultdict(int)


def sha(f): return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def show(s): return s.replace('\n','⏎').replace(' ','␣')
def strip(s): return s.translate(str.maketrans('', '', SEP))
def line(*a): print(*a, file=output, flush=True)
def status(*a):
    msg = ' '.join(map(str, a)) + f'  elapsed_s={time.monotonic()-START:.1f}'
    line(msg); print(msg, flush=True)

def identity(label):
    files = (WEIGHTS, CONFIG, PAGES, 'PREREG.md', 'analyze.py')
    v = tuple(sha(p) for p in files)
    for f,d in zip(files, v): line(label, Path(f).name, 'sha256', d)
    assert v[0]==EXPECTED and v[1]=='36905e2a909714a867c95c0b68c1d2563d7e7048c81532bddb2acd359bc80092'
    assert v[2]=='65beb3fa5bed8000b6cb0a0b5ce54cf524fae7458129f012e011f9c4e81fd81e'
    return v

def test(key, a, b=0.):
    e=float((a-b).abs().max()); checked[key] += 1
    errors[key]=max(errors[key],e)
    assert e < 1.e-10, (key,e)

def encode(texts):
    I=t.tensor([m.encode(s) for s in texts]); assert not I.eq(1).any()
    return I

def norm(x): return x / (x.square().mean(-1,keepdim=True)+1e-6).sqrt()
def proj(x, name): return x @ W[name].T
def shift(x):
    k=x.clone(); k[:,0,:64]=0; k[:,1:,:64]=x[:,:-1,:64]; return k

def mlp(x,l=1):
    return x + proj(proj(norm(x),f'layers.{l}.first').relu(), f'layers.{l}.second')

def finish(base,w): return norm(mlp(base+w))
def query(base,w): return proj(finish(base,w),'pointer.q')
def keys(base,w): return shift(proj(finish(base,w),'pointer.k'))
def dot(q,k): return (q[:,None,:] @ k.transpose(1,2))[:,0]/SCALE

def mix(z,s,I):
    b=t.cat((z,s),dim=1).softmax(1); c=b[:,384:]
    return b[:,:384].scatter_add(1,I,c), c

def win(x): return (x>.5).double()+.5*(x==.5).double()
def towards(x,sign): return x if sign=='N' else 1-x

def positions(k,long): return [35-7*(k-i-1)-7*long for i in range(k)]

class Trace:
    """Recipient states. base = residual excluding L1H1 before the final MLP."""
    def __init__(self,I,verify=False):
        B,T=I.shape; self.I=I
        x=m.embed[I]; top=t.ones(T,T,dtype=t.bool).triu(1)
        for l in (0,1):
            u=norm(x); adds=[]
            for i in (0,1):
                h=f'layers.{l}.heads.{i}'
                q=proj(u,h+'.q'); k=shift(proj(u,h+'.k')); v=proj(u,h+'.v')
                con=q @ k.transpose(1,2) / SCALE
                p=W[f'position.{i}'][:T,:T]
                a=(con+p).masked_fill(top,-t.inf).softmax(-1)
                if verify:
                    test('causal_attention',a.triu(1)); test('attention_sum',a.sum(2),1.)
                adds.append(proj(a @ v,h+'.o'))
            if l==0: x=mlp(x+(adds[0]+adds[1]),0)
        self.base=x+adds[0]; self.write=adds[1]
        self.att=a[:,-1]; self.hp=p[-1]; self.hlocal=con[:,-1].softmax(-1)
        self.wlocal=proj((self.hlocal[:,None,:] @ v)[:,0],H+'.o')
        self.pp=W['position.2'][T-1,:T]
        y=finish(self.base,self.write); off=norm(mlp(self.base))
        self.Q=proj(y[:,-1],'pointer.q'); self.K=shift(proj(y,'pointer.k'))
        self.Q0=proj(off[:,-1],'pointer.q'); self.K0=shift(proj(off,'pointer.k'))
        self.z=y[:,-1] @ m.unembed.T + W['bias'][T-1]
        self.s=dot(self.Q,self.K)+self.pp
        self.p,self.copy=mix(self.z,self.s,I)
        if verify:
            for label,model in [('stock',m),('zero',zero)]:
                cache={}; lp=model.forward(I,cache)[:,-1]; cc=cache['copy'][:,-1]
                if label=='stock':
                    yhat,c,ss=self.p,self.copy,self.s
                    test('stock_head',self.att,cache[H][:,-1])
                else:
                    ss=dot(self.Q0,self.K0)+self.pp
                    z=off[:,-1] @ m.unembed.T + W['bias'][T-1]
                    yhat,c=mix(z,ss,I)
                test(label+'_logp',yhat.log(),lp); test(label+'_copy',c,cc)
                test(label+'_cond',ss.softmax(1),cc/cc.sum(1,keepdim=True))
                test(label+'_future_copy',cache['copy'].triu(1))
            test('no_op_write_Q',query(self.base[:,-1],self.write[:,-1]),self.Q)
            test('no_op_write_K',keys(self.base,self.write),self.K)
            checked['verified_pages']+=B

    def measure(self, donors=None):
        I=self.I; b=t.arange(len(I)); last=I.size(1)-1
        assert (I[:,-1]==DOT).all()
        prev=I.roll(1,1)==DOT; prev[:,0]=False
        n=prev & (I==N); u=prev & (I==T); both=n|u
        assert (n.any(1) & u.any(1)).all() and not both[:,-1].any()
        oldest=both.long().argmax(1); newest=last-both.flip(1).long().argmax(1)
        d={}
        def part(a,mask=n): return (a*mask).sum(1)
        def share(a): return part(a)/part(a,both)
        def put(s): return share(s.softmax(1))
        def route(q,k): return put(dot(q,k)+self.pp)
        def summarize(name,a):
            d[name]=share(a); d[name+'N']=part(a); d[name+'T']=part(a,u); d[name+'Cov']=part(a,both)
            best=a.masked_fill(~both,-1).argmax(1)
            d[name+'TopN']=n[b,best].double(); d[name+'First']=a[b,oldest]/d[name+'Cov']; d[name+'Last']=a[b,newest]/d[name+'Cov']
            d[name+'Win']=win(d[name]); d[name+'AllN']=part(a,I==N); d[name+'AllT']=part(a,I==T)
            d[name+'All']=d[name+'AllN']/(d[name+'AllN']+d[name+'AllT'])
        summarize('H',self.att); summarize('P',self.s.softmax(1))
        d['budget']=self.copy.sum(1); d['mixN']=self.p[:,N]; d['mixT']=self.p[:,T]
        d['count']=share(t.ones_like(self.s)); d['Hpos']=put(self.hp[None,:]); d['Ppos']=put(self.pp[None,:])
        d['Hflat']=share(self.hlocal); d['Pflat']=put(self.s-self.pp)
        d['PviaHflat']=route(query(self.base[:,-1],self.wlocal),self.K)
        d['minusQ']=route(self.Q0,self.K); d['minusK']=route(self.Q,self.K0); d['off']=route(self.Q0,self.K0)
        d['gainQ']=d['P']-d['minusQ']; d['gainK']=d['P']-d['minusK']
        d['restoreQ']=d['minusK']-d['off']; d['restoreK']=d['minusQ']-d['off']
        d['int']=d['gainQ']-d['restoreQ']; d['symQ']=(d['gainQ']+d['restoreQ'])/2
        d['symK']=(d['gainK']+d['restoreK'])/2
        test('split',d['symQ']+d['symK'],d['P']-d['off'])
        test('joint_vs_cond',share(self.copy),d['P'])
        test('coverage',d['PN']+d['PT'],d['PCov'])
        test('collapsed_sums',d['P'],self.s.masked_fill(~both,-t.inf).softmax(1).mul(n).sum(1))
        # Final row can affect the current half of the self key, not any earlier key.
        k=self.K.clone(); k[:,-1]=self.K0[:,-1]
        test('only_last_write_to_K',route(self.Q,k),d['P'])
        d['qNet']=win(d['P'])-win(d['minusQ'])
        d['kNet']=win(d['P'])-win(d['minusK'])
        if donors is not None:
            for tag,idx in donors.items():
                w=self.write[idx]
                q=query(self.base[:,-1],w[:,-1]); k=keys(self.base,w)
                d[tag+'Q']=route(q,self.K); d[tag+'K']=route(self.Q,k); d[tag+'Both']=route(q,k)
                # Only the write in the recipient residual is replaced. Freeze slot ids, positions, and z.
                mask=(idx==b)
                if mask.any():
                    for suffix in ['Q','K','Both']: test('identity_'+tag+suffix,d[tag+suffix][mask],d['P'][mask])
                if tag=='rev':
                    dk=self.K.clone(); dk[:,-1]=k[:,-1]
                    test('donor_last_write_to_K',route(self.Q,dk),d['P'])
                    # direct coincidence with recipient on all writes through the first active stop (causality)
                    test('pre_separator_writes',self.write[b,oldest-1],w[b,oldest-1])
            # Compare the winner in the full vocabulary + copy distribution with conditional routing.
            for label,q,k in [('qOff',self.Q0,self.K),('kOff',self.Q,self.K0)]:
                p,c=mix(self.z,dot(q,k)+self.pp,I)
                d[label+'Budget']=c.sum(1); d[label+'N']=p[:,N]; d[label+'T']=p[:,T]
            for tag,route0 in [('stock',self.s),('qminus',dot(self.Q0,self.K)+self.pp)]:
                inc=route0.clone(); inc[b,oldest]+=1.
                d[tag+'Boost']=put(inc)
        assert all(t.isfinite(val).all() for val in d.values())
        return d

    def null(self,ii,jj):
        # NT, TN, no repeat. One global random unit vector per control. Broadcast over frames.
        g=t.Generator().manual_seed(12207); v=t.randn(128,128,generator=g); v=v/v.norm(dim=-1,keepdim=True)
        def perturb(idx,wd,mag,sign):
            base=self.base[idx,-1]; dw=mag[:,None,None]*sign*v[None,:,:]
            q=query(base[:,None,:],wd[:,None,:]+dw)
            scores=(q @ self.K[idx].transpose(1,2))/SCALE+self.pp
            ia,ib=positions(2,0); a=(scores[:,:,ia]-scores[:,:,ib]).sigmoid() # older sign regardless of kind
            return a
        w0=self.write[ii,-1]; w1=self.write[jj,-1]; diff=(w1-w0).norm(dim=1)
        return (perturb(ii,t.zeros_like(w0),w0.norm(dim=1),1),perturb(ii,w0,diff,1),perturb(jj,w1,diff,-1))


def anchors(pages):
    lex=[strip(s) for s in pages[:1024]]; assert min(map(len,lex))>=24
    for tag,att,p in [('N',.39228,.42533),('T',.17990,.04706)]:
        texts=['~'+x[:8]+'。'+MARK[tag]+x[8:13]+'。' for x in lex]
        both=[]
        for batch in encode(texts).split(64):
            tr=Trace(batch,verify=True); both.append(t.stack([tr.att[:,10],tr.p[:,N]],1))
        aa,pp=t.cat(both).mean(0).tolist()
        assert f'{aa:.5f}'==f'{att:.5f}' and f'{pp:.5f}'==f'{p:.5f}'
        line(f'D75 B anchor 1024 X={tag} attention={aa:.5f} P(⏎)={pp:.5f} PASS')
    status('D75 anchor 4/4 PASS')


def frames(pages):
    rng=random.Random(1222026); result=[]; fallback=0
    with Path('lexicon.tsv').open('w') as out:
        print('id\tfirst_seed\tA\tB\tC\tD\tE\tpad\tinactive1\tinactive2',file=out)
        for f in range(R):
            start=1024+4*f; group=pages[start:start+4]; full=''.join(map(strip,group))
            runs=[run for s in group for run in re.findall('[一-鿿]+',s)]
            strings=[]; spare=full
            for passno,src in enumerate((runs,list(map(strip,group)),[full])):
                if len(strings)==5: break
                if passno==1: fallback+=1
                pool=[s[i:i+5] for s in src for i in range(len(s)-4)]; rng.shuffle(pool)
                for x in pool:
                    if x[-1] in {u[-1] for u in strings} or x not in spare: continue
                    strings.append(x); spare=spare.replace(x,'#',1)
                    if len(strings)==5: break
            assert len(strings)==5 and len({x[-1] for x in strings})==5
            rng.shuffle(strings); spare=spare.replace('#','')
            for _ in range(1000):
                filler=''.join(rng.sample(spare,21)); pad,in1,in2=filler[:7],filler[7:14],filler[14:]
                contexts=[pad,in1,in2,pad+in1+in2,in1+in2]
                if all((a+x).count(y)==int(x==y) and (x!=y or (a+x).find(y)==len(a)) for a in contexts for x in strings for y in strings): break
            else: raise ValueError('could not prevent an accidental lead')
            result.append((strings,pad,in1,in2))
            print(f,7500001+start,*strings,pad,in1,in2,sep='\t',file=out)
    line('Lexical frames',len(result),'pages per frame 4; uninterrupted phrase pool insufficient in',fallback,'frames. Source seeds',7500001+1024,'through',7500001+2048-1)
    line('lexicon.tsv sha256',sha('lexicon.tsv'))
    return result


def page(frame,order,repeat,long):
    strings,pad,in1,in2=frame; k=len(order); words=strings[4-k:4]; final=strings[-1]
    if repeat:
        final=strings[3]; words[repeat-1],words[-1]=words[-1],words[repeat-1]
    pre=''.join([in1,in2][:4-k]); s='~'+('' if long else pad)+pre
    s+=''.join(x+'。'+MARK[z] for x,z in zip(words,order))+(pad if long else '')+final+'。'
    assert len(s)==42 and s.count('。')==k+1 and s.count(final)==1+int(bool(repeat))
    for j,(pos,z) in enumerate(zip(positions(k,long),order),1):
        assert s[pos-1:pos+1]=='。'+MARK[z] and (s[pos-6:pos-1]==final)==(j==repeat)
    return s


def orders(k): return [''.join(o) for o in itertools.product('NT',repeat=k) if len(set(o))>1]

def synthetic(fr):
    result={}; nulls=[]; num=0
    for long,k in itertools.product((0,1),(2,3,4)):
        for o in orders(k):
            if o>o[::-1]: continue
            pair=[o] if o==o[::-1] else [o,o[::-1]]
            cells=list(itertools.product(pair,range(k+1)))
            pulls=defaultdict(list)
            for lo in range(0,R,16):
                part=fr[lo:lo+16]; B=len(part)
                texts=[page(f,order,j,long) for order,j in cells for f in part]
                num+=len(texts); I=encode(texts)
                idx=t.arange(len(I)).view(len(cells),B)
                def permutation(which):
                    ids=t.cat([idx[cells.index(which(*cell))] for cell in cells])
                    assert t.equal(ids[ids],t.arange(len(ids))); return ids
                rev=permutation(lambda x,j:(x[::-1],j))
                mat=permutation(lambda x,j:(x,k+1-j if j else 0))
                pos=positions(k,long); keep=t.ones(42,dtype=t.bool); keep[pos]=False
                assert t.equal(I[:,keep],I[rev][:,keep]) and t.equal(I[:,pos].flip(1),I[rev][:,pos])
                assert t.equal(I[:,pos],I[mat][:,pos]) and t.equal(I[:,-6:],I[mat][:,-6:])
                assert t.equal(I.sort(1).values,I[mat].sort(1).values)
                tr=Trace(I,verify=(lo==0))
                d=tr.measure({'rev':rev,'match':mat})
                if long==0 and k==2:
                    nulls.append(tr.null(idx[cells.index(('NT',0))],idx[cells.index(('TN',0))]))
                for key,val in d.items(): pulls[key].append(val.view(len(cells),B))
            joined={key:t.cat(xs,1) for key,xs in pulls.items()}
            for i,(order,j) in enumerate(cells): result[long,order,j]={key:x[i] for key,x in joined.items()}
        status('Synthetic gap',('short','long')[long], 'k',k,'done; cumulative prefixes',num)
    assert num==R*len(result)==51200
    line('Synthetic prefixes',num,'cells',len(result),'frames',R,'length 42, final query 41, 5 Han lead; N=⏎ T=~. No unknown tokens.')
    for long in (0,1):
        for k in (2,3,4):
            pos=positions(k,long); line('Gap',('short','long')[long],'slots',pos,'lags',[41-p for p in pos])
    return result,tuple(t.cat(v) for v in zip(*nulls))


def natural(pages):
    chosen=[]; counts=defaultdict(int)
    for i,s in enumerate(pages):
        marks=[]
        for j,ch in enumerate(s):
            if ch!='。': continue
            if len(set(marks))==2:
                chosen.append((i,s[:j+1],''.join(marks))); counts[marks[-1]]+=1; break
            if j+1<len(s) and s[j+1] in '\n~': marks.append('N' if s[j+1]=='\n' else 'T')
    chosen.sort(key=lambda v:len(v[1])); ds=defaultdict(list)
    for length,group in itertools.groupby(chosen,key=lambda v:len(v[1])):
        I=encode([s for i,s,o in group])
        for batch in I.split(64):
            d=Trace(batch,verify=True).measure()
            for key,val in d.items(): ds[key].append(val)
    line('DESCRIPTIVE reused pages 2048; first mixed event available',len(chosen),'latest counts',dict(counts),'not independent of lexical frames')
    if not chosen: return
    d={key:t.cat(v) for key,v in ds.items()}; seq=[v[2] for v in chosen]
    for title,crit in [('all',lambda x:True),('NT',lambda x:x=='NT'),('TN',lambda x:x=='TN'),
                       ('N_older_minority',lambda x:x[-1]=='T' and x.count('N')<x.count('T')),
                       ('T_older_minority',lambda x:x[-1]=='N' and x.count('T')<x.count('N')),
                       ('latest_N',lambda x:x[-1]=='N'),('latest_T',lambda x:x[-1]=='T')]:
        keep=t.tensor(list(map(crit,seq))); n=int(keep.sum()); line('natural',title,'n',n)
        if not n: continue
        sub={key:v[keep] for key,v in d.items()}
        line('  '+means(sub,'H P HCov PCov Hpos Ppos Hflat Pflat minusQ minusK gainK qNet budget mixN mixT'))
        if n>=2: line('  gainQ',estimate(sub['gainQ'],boot(n)))
        line('  Q switches N',cross(sub['minusQ'],sub['P']))


def boot(n):
    rng=t.Generator().manual_seed(12227)
    a=t.randint(n,(BOOT,n),generator=rng)
    return t.zeros(BOOT,n).scatter_add_(1,a,t.ones(BOOT,n))/n

def ci(x,b=None):
    z=(resample if b is None else b)@x
    return (float(x.mean()),*t.quantile(z,t.tensor([.025,.975])).tolist())

def estimate(x,b=None):
    mu,lo,hi=ci(x,b)
    return f'{mu:+.5f} [{lo:+.5f}, {hi:+.5f}]'

def means(d,names): return ' '.join(f'{key}={float(d[key].mean()):.5f}' for key in names.split())

def cross(x,y):
    up=int(((x<.5)&(y>.5)).sum()); dn=int(((x>.5)&(y<.5)).sum())
    up2=int(((x<.48)&(y>.52)).sum()); dn2=int(((x>.52)&(y<.48)).sum())
    return f'up={up}/{len(x)} down={dn}/{len(x)} net={float((win(y)-win(x)).mean()):+.5f} strictUp={up2}/{len(x)} strictDown={dn2}/{len(x)}'


def report_table(data):
    cols=list(next(iter(data.values())))
    with Path('cells.tsv').open('w') as out:
        w=csv.writer(out,delimiter='\t',lineterminator='\n'); w.writerow(['gap','order','repeat','matched_sign','frames']+cols)
        for (long,o,j),d in sorted(data.items()):
            w.writerow([('short','long')[long],o,j,o[j-1] if j else '-',R]+[f'{float(d[c].mean()):.9f}' for c in cols])
    line('cells.tsv',len(data),'cells; readout columns',len(cols),'sha256',sha('cells.tsv'))
    line('TABLE: N share among earlier full-stop N/T followers. H=head, P=conditional pointer; Win=fraction of frames; pos=position-only; flat=no local positional term. All H/P/rev/match shares refer to N.')
    for long in (0,1):
        for k in (2,3,4):
            for o in orders(k):
                d=data[long,o,0]; line(('long' if long else 'short'),o,'novel',means(d,'count H HWin Hpos Hflat P PWin Ppos Pflat PviaHflat HTopN PTopN HCov PCov HN HT PN PT PAllN PAll PAllT budget mixN mixT'))
                line('  '+'; '.join(f'repeat{j}({o[j-1]}) '+means(data[long,o,j],'H P HFirst PFirst gainQ') for j in range(1,k+1)))
    line('CONFLICT breakdown, no repeat. Uncertainty over 256 independent groups of 4 source pages; 4000 paired resamples, 95% intervals.')
    for long in (0,1):
        for o in ['NT','TN','NNT','TTN','NTT','TNN','NNTT','TTNN','NTTT','TNNN','NNNT','TTTN']:
            d=data[long,o,0]
            line('long' if long else 'short',o,'H',estimate(d['H']),'P',estimate(d['P']),'P minus H',estimate(d['P']-d['H']))
            line('  ',means(d,'P minusQ minusK off gainQ gainK restoreQ restoreK int symQ symK revQ revK revBoth'))
            line('  gainQ',estimate(d['gainQ']),'gainK',estimate(d['gainK']),'Q restores N',cross(d['minusQ'],d['P']))
            line('  reversal donor ΔN: Q',estimate(d['revQ']-d['P']),'K',estimate(d['revK']-d['P']),'both',estimate(d['revBoth']-d['P']),'Q flips',cross(d['P'],d['revQ']))
            line('  budget and full output with frozen vocabulary: ',means(d,'budget qOffBudget kOffBudget mixN mixT qOffN qOffT kOffN kOffT'))
            if o.count(o[0])==1:
                for base,key in [('P','stockBoost'),('minusQ','qminusBoost')]:
                    line('  +1 nat to oldest vs',base,'older wins',cross(towards(d[base],o[0]),towards(d[key],o[0])))
    # Balance order orientation before reporting a sign-neutral recency or match effect.
    for long in (0,1):
        for o in ('NT','NTT','NTTT','NNTT'):
            o2=o.translate(str.maketrans('NT','TN')); k=len(o)
            line('long' if long else 'short','paired orientations',o,o2,'shares of initial sign (older only)')
            for j in (0,1,k):
                a,b=data[long,o,j],data[long,o2,j]
                s={key:(a[key]+1-b[key])/2 for key in ['H','P','Hpos','Ppos','Hflat','Pflat','PviaHflat','revQ','revK','revBoth','matchQ','matchK','matchBoth']}
                line('  repeat',j,means(s,'H P Hpos Ppos Hflat Pflat PviaHflat revQ revK revBoth matchQ matchK matchBoth'))
            pair=repeat_delta(data,long,o,o2)
            line('  repeat oldest - latest H',estimate(pair['H']),'P',estimate(pair['P']),'P-H',estimate(pair['P']-pair['H']))
            line('  repeated phrase exchange: on latest-match, borrow oldest-match writes, older sign ΔQ',estimate(pair['toOldQ']),'ΔK',estimate(pair['toOldK']),'ΔBoth',estimate(pair['toOldBoth']))
            line('  on oldest-match, borrow latest-match writes, older sign ΔQ',estimate(pair['toNewQ']),'ΔK',estimate(pair['toNewK']),'ΔBoth',estimate(pair['toNewBoth']))
            for label in (o,o2):
                a=data[long,label,1]; b=data[long,label,k]
                line('  ',label,'repeat oldest - latest, older sign ΔH',estimate(towards(a['H'],label[0])-towards(b['H'],label[0])),'ΔP',estimate(towards(a['P'],label[0])-towards(b['P'],label[0])))
    for o in ('NT','TN','NTT','TNN','NTTT','TNNN'):
        for j in (0,1,len(o)):
            d=data[0,o,j]; s=o[0]; cv=lambda key:towards(d[key],s)
            line('short',o,'repeat',j,'toward OLD',s,'Q gain',estimate(cv('P')-cv('minusQ')),'K gain',estimate(cv('P')-cv('minusK')),'Q flips',cross(cv('minusQ'),cv('P')))
            line('  toward OLD',s,'donor Q',estimate(cv('revQ')-cv('P')),'K',estimate(cv('revK')-cv('P')),'Q flips',cross(cv('P'),cv('revQ')))


def repeat_delta(data,long,o,o2):
    result=[]
    for label in (o,o2):
        a=data[long,label,1]; b=data[long,label,len(label)]; sign=1 if label[0]=='N' else -1
        row={key:sign*(a[key]-b[key]) for key in ('H','P')}
        for tag,d in [('toOld',b),('toNew',a)]:
            for suffix in ('Q','K','Both'): row[tag+suffix]=sign*(d['match'+suffix]-d['P'])
        result.append(row)
    return {key:(result[0][key]+result[1][key])/2 for key in result[0]}


def scored(data,null):
    line('SCORED: short gap; repeat=0 (novel) except prediction 3. Size gates apply to means.')
    a,b=data[0,'NT',0],data[0,'TN',0]
    h1=all(ci(d['H'])[1]>.5 for d in (a,b))
    line('1. N attention in NT',estimate(a['H']),'TN',estimate(b['H']),'PASS' if h1 else 'FAIL')
    tests=[]
    for o,sg in [('NT','T'),('TN','N'),('NNT','N'),('TTN','T')]:
        x=data[0,o,0]['P']; ok=ci(towards(x,sg))[1]>.5; tests.append(ok)
        line('2.',o,'predict',sg,'observed N share',estimate(x),'PASS' if ok else 'FAIL')
    h2=all(tests)
    rd=repeat_delta(data,0,'NT','TN'); diff=rd['P']-rd['H']
    h3=ci(rd['P'])[0]>=.02 and ci(rd['P'])[1]>0 and ci(diff)[1]>0
    line('3. repeat old - repeat latest (older share) H',estimate(rd['H']),'P',estimate(rd['P']),'P-H',estimate(diff),'PASS' if h3 else 'FAIL')
    rndq,rndA,rndB=null
    null4=(rndq-a['minusQ'][:,None]).mean(0)
    null5=((rndA-a['P'][:,None])+(rndB-(1-b['P'][:,None]))).mean(0)/2
    def comp(tag,x,obs):
        threshold=float(t.quantile(x,.95)); line(tag,'128 random directions',f'p95={threshold:+.5f} max={float(x.max()):+.5f} mean={float(x.mean()):+.5f}',f'at_least_observed={int((x>=obs).sum())}/128')
        return obs>threshold
    ctrl4=comp('4. Q restore NT',null4,float(a['gainQ'].mean()))
    net=a['qNet']; q=ci(a['gainQ']); k=ci(a['gainK']); nt=ci(net)
    h4=q[0]>=.05 and q[0]>abs(k[0]) and ctrl4 and nt[0]>=.05 and q[1]>0 and nt[1]>0
    line('4. NT Q gain',estimate(a['gainQ']),'K gain',estimate(a['gainK']),'Q net wins',estimate(net),cross(a['minusQ'],a['P']),'PASS' if h4 else 'FAIL')
    direct=a['revQ']-a['P']; reverse=b['P']-b['revQ']; avg=(direct+reverse)/2
    ctrl5=comp('5. reverse order',null5,float(avg.mean()))
    h5=ci(avg)[0]>=.01 and ci(avg)[1]>0 and ctrl5 and min(float(direct.mean()),float(reverse.mean()))>0
    line('5. borrow reversal Q toward older sign NT',estimate(direct),'TN',estimate(reverse),'pooled',estimate(avg),'PASS' if h5 else 'FAIL')
    for suffix in ['K','Both']:
        x=(a['rev'+suffix]-a['P']+b['P']-b['rev'+suffix])/2
        line('5. pooled reversal',suffix,estimate(x))
    results=(h1,h2,h3,h4,h5); passed=sum(results)
    verdict='SUPPORTED' if passed==5 else ('REFUTED' if not passed else 'PARTIALLY SUPPORTED')
    line('thresholds: winner 0.5; P repeat 0.02; NT gain and net 0.05; reversal 0.01; crossing margins 0.48 0.52; direction percentile 95%.')
    line('PREDICTIONS',' '.join(f'{i}={"PASS" if r else "FAIL"}' for i,r in enumerate(results,1)))
    return f'D122 {verdict} {passed}/5'


def illustrations(data,fr):
    line('ILLUSTRATIONS First qualifying frames, no new tests. Each sign-oriented share (not necessarily N).')
    for o in ['NT','TN','NTT','TNN','NTTT','TNNN']:
        for j in (0,1):
            d=data[0,o,j]; sign=o[0]
            for method,start,end in [('restore','minusQ','P'),('donor','P','revQ')]:
                x=towards(d[start],sign); y=towards(d[end],sign)
                mask=(x<.48)&(y>.52)
                if not mask.any(): mask=(x<.5)&(y>.5)
                ix=mask.nonzero().flatten()
                if not len(ix): continue
                i=int(ix[0]); s=show(page(fr[i],o,j,0)); hs=towards(d['H'],sign)
                line(f'{method} {o} repeat={j} frame={i} {s} old={sign} H={float(hs[i]):.5f} {start}={float(x[i]):.5f} {end}={float(y[i]):.5f}')


def main():
    global m,zero,W,N,T,DOT,resample
    status('D122 L1H1 | D75 follow-up | fixed prefix, raw double, no training | 2026-12-27')
    hashes=identity('start')
    m=load(threads=1); zero=load(threads=1); W=m.W; N,T,DOT=m.encode('\n~。')
    assert t.get_num_threads()==1 and m.embed.device.type=='cpu' and m.embed.dtype==t.float64
    assert m.c['width']==WIDTH and m.c['heads']==2 and m.c['layers']==2 and m.c['vocab']==384
    zero.W[H+'.o'].zero_(); assert W[H+'.o'].norm()>0
    line('CPU threads',t.get_num_threads(),'nice',os.nice(0),'torch',t.__version__,'N T dot ids',N,T,DOT)
    pages=json.loads(PAGES.read_text()); assert len(pages)==2048
    assert all(s[0]=='~' and len(s)==81 and not set(s)-set(m.vocab) and '＊' not in s for s in pages)
    assert all(m.generate('~',80,temperature=.85,seed=7500001+i)==pages[i] for i in (0,1024,2047))
    line('Source endpoint checks PASS 3/3')
    anchors(pages)
    fr=frames(pages); resample=boot(R)
    data,null=synthetic(fr)
    report_table(data); illustrations(data,fr); natural(pages)
    verdict=scored(data,null)
    for key in sorted(errors): line(f'CHECK {key}: PASS max_abs={errors[key]:.3e} groups={checked[key]}')
    line('CHECK independent stock and zero-O API on',checked['verified_pages'],'prefixes, worst',f'{max(errors.values()):.3e}')
    poem=m.generate('~',80,temperature=.85,seed=20261227); Path('poem.txt').write_text(poem)
    line('stock poem seed 20261227',show(poem),'sha256',sha('poem.txt'))
    assert identity('end')==hashes
    status('GATES PASS hashes unchanged; '+verdict)

if __name__=='__main__':
    with Path('output.txt').open('w') as output: main()
