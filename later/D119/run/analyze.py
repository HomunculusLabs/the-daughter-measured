"""D119. Run inside the run directory via dispatcher/dpy analyze.py
No changed text or training. Bits of the path mask: K0 K1 V0 V1 P (low to high).
"""
import sys
sys.dont_write_bytecode = True
import gzip, hashlib, json, math, time, traceback
from pathlib import Path
from types import SimpleNamespace as NS
from collections import defaultdict
from itertools import permutations
from copy import copy
from contextlib import redirect_stdout
ROOT = Path(__file__).resolve().parent
assert Path.cwd() == ROOT
sys.path.insert(0, str(ROOT.parents[1]))
import torch
import torch.nn.functional as F
from tools.common import WDIR, load, poem
from daughter import rms_norm as norm

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
torch.set_grad_enabled(False)
START = time.monotonic()
WEIGHTS = Path(WDIR)/'model.safetensors'
CONFIG = Path(WDIR)/'config.json'
PIN = '7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
DATA = {'A': ('on', 4200001, 2048, '154232d091c2854b7593f9ccd25a50697f6f8bb456199fb370aa526641117bdd'),
        'B': ('fresh-on', 4210001, 1024, '437cbda1681e232f5fa0d821a31b2f8f32033a4dd01fe5c0ff0367357f6294e6')}
NREP = 1000
BATCH = 32
LABELS = ('LF','~')
SOURCES = ('S','W','SW')
NAMES = ['layers.1.heads.0','layers.1.heads.1','pointer']
K,V,P = 3,12,16
PATH = {K:'K', V:'V', P:'P'}
# Extremes and the single-head variants needed by nested split (no crossing of two internal splits).
KV_MASKS = [j for j in range(16) if (j&K) in (0,K) or (j&V) in (0,V)]
COMBOS = {0:'empty', K:'K', V:'V', P:'P', K|V:'KV', K|P:'KP', V|P:'VP', K|V|P:'KVP'}
CHECKS = defaultdict(float)

def stamp(*items): print('elapsed=%.2fs' % (time.monotonic()-START), *items, flush=True)
def digest(file): return hashlib.sha256(Path(file).read_bytes()).hexdigest()
def hashes(): return {str(p.name):digest(p) for p in (WEIGHTS, CONFIG, ROOT/'PREREG.md', ROOT/'analyze.py')}
def gate(name,err):
    e = float(err)
    assert math.isfinite(e) and e < 1e-9, (name,e)
    CHECKS[name] = max(CHECKS[name], e)

def pages(tag):
    name,seed,n,checksum=DATA[tag]
    f=ROOT.parent/'20261224-wave5-D42'/('poems-'+name+'.jsonl.gz')
    assert digest(f)==checksum
    with gzip.open(f, 'rt', encoding='utf8') as data: text=[json.loads(next(data)) for _ in range(n)]
    assert all(text[i]==poem(m, seed+i) for i in (0,n-1))
    assert all(len(s)==81 and s[0]=='~' and all(ch in m.id for ch in s) for s in text)
    ids=torch.tensor([m.encode(s[:80]) for s in text])
    assert not (ids==1).any()
    print(f'{tag}: D42 {f.name} sha256={checksum} poems={n} seeds={seed}..{seed+n-1} bare ~, 80 draws at 0.85; endpoints 2/2 match stock; query t=0..79')
    return ids

def mlp(x,l):
    return x + (norm(x) @ W[f'layers.{l}.first'].T).relu() @ W[f'layers.{l}.second'].T

def head(h,l,i):
    name=f'layers.{l}.heads.{i}'
    a=m._scores(h,name,i).softmax(-1)
    return (a @ (h @ W[name+'.v'].T)) @ W[name+'.o'].T

def buffer(x):
    # Full sequence pass in a single treatment. Used ONLY as a causal history donor and
    # as the source of the incoincident current layer-one input before the history reads.
    h=norm(x); vals=[]; keys=[]; writes=[]
    for i,name in enumerate(NAMES[:2]):
        k=h @ W[name+'.k'].T
        v=h @ W[name+'.v'].T
        keys.append(shift(k)); vals.append(v)
        a=m._scores(h,name,i).softmax(-1)
        writes.append((a @ v) @ W[name+'.o'].T)
    u=norm(mlp(x+(writes[0]+writes[1]),1))
    keys.append(shift(u @ W['pointer.k'].T))
    return NS(x=x,h=h,v=vals,k=keys,u=u)

def shift(k):
    return torch.cat([F.pad(k[:,:-1,:64], (0,0,1,0)),k[:,:,64:]],dim=-1)

class Read:
    """Rectangular batch of the selected rows. Padding never enters an estimate."""
    def __init__(self,ids):
        self.ids=ids
        b,t=ids.shape; self.T=t
        bn,tn=(ids==dot).nonzero(as_tuple=True)
        counts=(ids==dot).sum(-1); M=int(counts.max())
        valid=torch.arange(M)[None,:]<counts[:,None]
        j=torch.zeros((b,M),dtype=torch.long);j[valid]=tn
        self.valid=valid;self.j=j;self.bi=bn;self.ti=tn;self.rows=torch.arange(b)[:,None]
        self.upper=torch.arange(t)>j[...,None]
        self.pos=[W[f'position.{i}'][j,:t] for i in range(3)]
        self.bias=W['bias'][j]
        self.target_slots=torch.stack([(ids==v) for v in target],dim=-1).double()
        emb=m.embed[ids]; h=norm(emb)
        out0=head(h,0,0); out1=head(h,0,1)
        self.bank={}
        signs=sign_vocab[ids]
        for key,take in [('N',torch.zeros_like(signs)),('S',signs),('W',~signs),('SW',torch.ones_like(signs))]:
            rem=out0.masked_fill(take[...,None],0)
            self.bank[key]=buffer(mlp(emb+(rem+out1),0))
    def take(self,x): return x[self.rows,self.j]
    def project(self,h,i):
        name=NAMES[i]
        # Query and undelayed half of its own key, determined by the current computation.
        return (h @ W[name+'.q'].T, h @ W[name+'.k'][64:].T)
    def scores(self,proj,don,i):
        q,kself=proj; k=don.k[i]
        scores=q @ k.transpose(1,2)
        # Diagonal: first 64 coordinates are donated by t-1, last 64 always recomputed at t.
        corr=((kself-self.take(k[:,:,64:]))*q[:,:,64:]).sum(-1)
        scores.scatter_add_(2,self.j[...,None],corr[...,None])
        return (scores / math.sqrt(128) + self.pos[i]).masked_fill_(self.upper,-torch.inf)
    def writes(self,cur,don,i):
        # Jointly form all 4 combinations of history K and V for one head.
        proj=self.project(self.take(cur.h),i)
        stock=self.bank['N'];vcur=self.take(cur.v[i]); out={}
        for kr,kd in [(0,stock),(1<<i,don)]:
            a=self.scores(proj,kd,i).softmax(-1)
            selfmass=a.gather(2,self.j[...,None]); a=a.scatter(2,self.j[...,None],0.)
            for vr,vd in [(0,stock),(4<<i,don)]:
                v=a @ vd.v[i]+selfmass*vcur
                out[kr|vr]=v @ W[NAMES[i]+'.o'].T
        return out
    def route_grid(self,source,q,validate=False):
        # q is the deletion bit at t. Donated final pointer keys must come from a
        # full earlier pass, not merely a recombination of K/V paths at the current t.
        don=self.bank[source]; cur=self.bank['SW' if q else 'N']; stock=self.bank['N']
        w0,w1=(self.writes(cur,don,i) for i in range(2)); x=self.take(cur.x)
        probs={}; parts={}
        for mask in KV_MASKS:
            u=norm(mlp(x+(w0[mask&5]+w1[mask&10]),1))
            logits=u @ m.unembed.T+self.bias
            f=logits.softmax(-1)[:,:,target]; logz=torch.logsumexp(logits,-1,keepdim=True)
            pp=self.project(u,2)
            for bit,b in [(0,stock),(P,don)]:
                s=self.scores(pp,b,2)
                g=(torch.logsumexp(s,-1,keepdim=True)-logz).sigmoid()
                c=s.softmax(-1) @ self.target_slots
                prob=(1-g)*f+g*c
                k=mask|bit
                probs[k]=prob[self.valid]
                if k in (0,31):
                    parts[k]=torch.stack((f[self.valid],c[self.valid],g[self.valid].expand(-1,2)),dim=1)
                if validate and k in (0,31,1,10,18,23,28):
                    # Reconstruct the full readout for comparison with a separately masked prefix.
                    ab=torch.cat((logits,s),-1).softmax(-1)
                    cp=ab[:,:,384:]; mix=ab[:,:,:384].scatter_add(2,self.ids[:,None,:].expand_as(cp),cp)
                    gate('mixture vs single softmax',(mix[:,:,target][self.valid]-probs[k]).abs().max())
                    yield_check(self,source,q,k,mix[self.valid],cp[self.valid])
        return probs,parts

def reference(ids,source,q,mask):
    """Slow independent one-prefix check. Build donor rows literally, run stock score code.
    Last row computed separately for any hybrid path interventions. No padding."""
    T=ids.shape[1];s=sign_vocab[ids]
    sel={'S':s,'W':~s,'SW':torch.ones_like(s)}[source].clone();sel[:,-1]=bool(q)
    emb=m.embed[ids];h=norm(emb);x0=head(h,0,0); x1=head(h,0,1)
    x=mlp(emb+(x0.masked_fill(sel[...,None],0)+x1),0)
    n=mlp(emb+(x0+x1),0); hx=norm(x);hn=norm(n)
    def use(a,b,bit): return a if mask&bit else torch.cat((b[:,:-1],a[:,-1:]),1)
    out=x[:,-1:]
    for i,name in enumerate(NAMES[:2]):
        att=m._scores(use(hx,hn,1<<i),name,i)[:,-1:].softmax(-1)
        val=use(hx,hn,4<<i) @ W[name+'.v'].T
        out=out+(att @ val) @ W[name+'.o'].T
    now=norm(mlp(out,1))
    past,hist=(x,hx) if mask&P else (n,hn)
    u=norm(mlp(past+head(hist,1,0)+head(hist,1,1),1))
    if mask==31: gate('all paths vs literal row masks',(u[:,-1:]-now).abs().max())
    u=torch.cat((u[:,:-1],now),1)
    logits=now[:,0] @ m.unembed.T + W['bias'][T-1]
    s=m._scores(u,'pointer',2)[:,-1,:]
    both=torch.cat((logits,s),-1).softmax(-1); c=both[:,384:]
    return both[:,:384].scatter_add(1,ids,c)[0],c[0]

def yield_check(r,source,q,k,full,cp):
    if source=='SW' and ((not q and k==0) or (q and k==31)):
        mod=m if not q else copy(m)
        if q:
            mod.W=m.W.copy();key='layers.0.heads.0.o';mod.W[key]=torch.zeros_like(W[key])
        cache={};gold=mod.forward(r.ids,cache).exp()
        s='zero O' if q else 'stock'
        gate(s+' vs Daughter.forward',(gold[r.bi,r.ti]-full).abs().max())
        gate(s+' copy vs Daughter.forward',(cache['copy'][r.bi,r.ti]-cp).abs().max())
    # All-path tests at dispersed times. Mixed-path tests include a K and V from different heads.
    for idx in (0,len(full)//2,len(full)-1):
        n=int(r.ti[idx])+1; page=int(r.bi[idx]); ids=r.ids[page:page+1,:n]
        y,c=reference(ids,source,q,k)
        label='prefix '+('row masks' if k==31 else 'partial paths')
        gate(label,max((full[idx]-y).abs().max(),(cp[idx,:n]-c).abs().max(),cp[idx,n:].abs().sum()))

def split(values):
    # Shapley on three blocks, then average both orders of heads within K and V.
    cols=defaultdict(float)
    for order in permutations([K,V,P]):
        start=0
        for b in order:
            end=start|b; key=PATH[b]
            cols[key]=cols[key]+(values[end]-values[start])/6
            if b!=P:
                i,j=(1,2) if b==K else (4,8)
                for h,(r,s) in enumerate([(i,j),(j,i)]):
                    delta=values[start|r]-values[start]+values[end]-values[start|s]
                    cols[key+str(h)]=cols[key+str(h)]+delta/12
            start=end
    gate('K+V+P',(cols['K']+cols['V']+cols['P']-(values[31]-values[0])).abs().max())
    for b in ('K','V'): gate('nested head sum',(cols[b]-cols[b+'0']-cols[b+'1']).abs().max())
    return cols

def measure(batch,validate):
    r=Read(batch); d={}
    lf=(batch==newline); st=(batch==tilde); prevdot=F.pad(batch[:,:-1]==dot,(1,0))
    def prior(y):return (y.long().cumsum(-1)-y.long())[r.bi,r.ti]
    meta=torch.stack((r.bi,r.ti,prior(lf),prior(lf&prevdot),prior(st&prevdot)),1)
    noLF=meta[:,2]==0
    for q in [0,1]:
        for src in SOURCES:
            vals,parts=r.route_grid(src,q,validate)
            if src=='S':d[q,'base']=vals[0]
            else:gate('sham history fixed across donors',(vals[0]-d[q,'base']).abs().max())
            d[q,src]=vals[31]-vals[0]
            sh=split(vals)
            for key,x in sh.items():d[q,src,key]=x
            if noLF.any():gate('no LF available: zero conditional copy',parts[31][noLF,1,0].abs().max())
            if src=='SW':
                for k,key in COMBOS.items():d[q,'alone',key]=vals[k]-vals[0]
                f0,c0,g0=parts[0].unbind(1); f1,c1,g1=parts[31].unbind(1)
                g=(g0+g1)/2; mid=(c1+c0-f1-f0)/2
                acc={'floor':f1-f0,'budget':g1-g0,'condCopy':c1-c0,'vMass':(1-g1)*f1-(1-g0)*f0,
                     'cMass':g1*c1-g0*c0,'viaFloor':(1-g)*(f1-f0),'viaAim':g*(c1-c0),'viaBudget':mid*(g1-g0)}
                for key,x in acc.items():d[q,key]=x
                for names in [('viaFloor','viaAim','viaBudget'),('vMass','cMass')]:
                    gate('mixture '+names[0],(sum(acc[k] for k in names)-d[q,src]).abs().max())
        d[q,'SxW']=d[q,'SW']-d[q,'S']-d[q,'W']
        for key in ('','K','V','P','K0','K1','V0','V1'):
            def component(s):return d[q,s,key] if key else d[q,s]
            for a,b in [('S','W'),('W','S')]:
                d[q,a+'credit',key]=(component(a)+component('SW')-component(b))/2
            gate('source allocation',(d[q,'Scredit',key]+d[q,'Wcredit',key]-component('SW')).abs().max())
    d['Y00']=d[0,'base'];d['Y01']=d[1,'base'];d['Y10']=d['Y00']+d[0,'SW'];d['Y11']=d['Y01']+d[1,'SW']
    d['past']=d[0,'SW']; d['query']=d['Y01']-d['Y00'];d['both']=d['Y11']-d['Y00']
    d['extra']=d[1,'SW'];d['I']=d['extra']-d['past'];d['queryAfterPast']=d['Y11']-d['Y10']
    gate('factorial identity',(d['past']+d['query']+d['I']-d['both']).abs().max())
    for key in ['K','V','P','K0','K1','V0','V1']:d['I',key]=d[1,'SW',key]-d[0,'SW',key]
    d['H3']=d[1,'Scredit','']-d[1,'Wcredit','']
    d['H4']=d[1,'SW','P']-d[1,'SW','K']-d[1,'SW','V']
    return meta,d

def collect(tag,ids):
    pieces=defaultdict(list); rows=[]
    for i,batch in enumerate(ids.split(BATCH)):
        meta,d=measure(batch,tag=='A' and i==0)
        meta[:,0]+=BATCH*i;rows.append(meta)
        for key,x in d.items(): pieces[key].append(x)
        if i==0 or (i+1)%8==0:stamp(tag,'pages',BATCH*(i+1))
    meta=torch.cat(rows);d={k:torch.cat(v)*100 for k,v in pieces.items()}
    assert torch.equal(meta[:,:2],(ids==dot).nonzero())
    assert all(x.isfinite().all() for x in d.values())
    return meta,d

def anchors(meta,d):
    assert len(meta)==28580
    result=torch.stack((d['query'].mean(0),d['both'].mean(0)),1).flatten()
    expected=torch.tensor([.361,2.451,4.946,8.259]);error=(result-expected).abs().max()
    print(f'D72 set A replay n={len(meta)} | LF local/global; ~ local/global pp:',*[f'{v:+.3f}' for v in result],f'max rounding error={error:.7f} pp, tolerance=0.001')
    assert error<.001
    print('D72 ANCHOR PASS',flush=True)

def boot_matrix(n,seed):
    g=torch.Generator().manual_seed(seed)
    idx=torch.randint(n,(NREP,n),generator=g)
    return torch.zeros((NREP,n)).scatter_add_(1,idx,torch.ones_like(idx,dtype=torch.float64))

def summarize(d,pg,sel,bw,keys):
    # Pair all metrics and contrasts at poem level. Keep zero-site poems in sampling frame.
    den=torch.bincount(pg[sel],minlength=bw.size(1)).double()
    x=torch.stack([d[k][sel] for k in keys],dim=1).flatten(1)
    sums=torch.zeros((bw.size(1),x.size(1))).index_add_(0,pg[sel],x)
    means=sums.sum(0)/den.sum(); boot=(bw@sums)/(bw@den[:,None])
    assert torch.isfinite(boot).all()
    allrows=torch.cat((means[None,:],boot),dim=0).reshape(-1,len(keys),2)
    return dict(zip(keys,allrows.unbind(1)))

def ci(x):
    lo,hi=torch.quantile(x[1:],torch.tensor([.025,.975]))
    return float(x[0]),float(lo),float(hi)
def fmt(x):
    a,b,c=ci(x);return f'{a:+.4f} [{b:+.4f}, {c:+.4f}]'
def show(x):return ' | '.join((fmt(x[:,0]),fmt(x[:,1]),fmt(x[:,0]-x[:,1])))
def short(x):return f'{x[0]:+.4f} {x[1]:+.4f}'

def report(tag,meta,d):
    n=DATA[tag][2];pg,t,nlf,npl,npt=meta.T
    seed=11901 if tag=='A' else 11902
    bw=boot_matrix(n,seed)
    groups={'all':pg>=0,'noLF':nlf==0,'hasLF':nlf>0,'oneLF':nlf==1,'multiLF':nlf>=2,
            'noDotLF':npl==0,'hasDotLF':npl>0,'bothPairs':(npl>0)&(npt>0)}
    print(f'\n{tag} | {n} poems, {len(pg)} full stops | paired 95% percentile intervals {NREP} poem resamples seed={seed}')
    print('Ypq levels in %, p=past deleted, q=current deleted. D0=past, D1=extra, I=D1-D0. Shifts in pp. Column order LF | ~ | LF minus ~.')
    ckeys=['Y00','Y10','Y01','Y11','past','query','both','extra','I','queryAfterPast']
    akeys=[]
    for q in [0,1]:
        akeys.extend([(q,'S'),(q,'W'),(q,'SxW'),(q,'Scredit',''),(q,'Wcredit','')])
        akeys.extend((q,'SW',k) for k in ('K','V','P','K0','K1','V0','V1'))
        akeys.extend((q,k) for k in ('floor','vMass','cMass','viaFloor','viaAim','viaBudget'))
    akeys.extend(('I',k) for k in ['K','V','P','K0','K1','V0','V1'])
    akeys+=['H3','H4']
    res={}; counts={}
    for label,sel in groups.items():
        np=int(torch.unique(pg[sel]).numel()); counts[label]=np
        size=int(sel.sum())
        print(f'\n{tag}/{label} sites={size} poems={np} weight={float(sel.double().mean()):.6f} D1 contribution to pooled pp LF ~: {short(d["extra"][sel].sum(0)/len(pg))}')
        assert np>0
        full=label in ['all','noLF','hasLF','bothPairs']
        a=summarize(d,pg,sel,bw,ckeys+akeys if full else ckeys);res[label]=a
        for key in ckeys:
            print(f'{tag}/{label} {key:<15} {show(a[key])}')
        # Signed marginal effects on the same endpoint, with source credits on each route.
        for q in [0,1]:
            print(f'{tag}/{label} D{q} source+route point estimates pp (pairs LF ~)')
            def pt(key):return short(d[key][sel].mean(0))
            print('   S_only',pt((q,'S')),'W_only',pt((q,'W')),'SxW',pt((q,'SxW')),'S_credit',pt((q,'Scredit','')),'W_credit',pt((q,'Wcredit','')))
            print('   direct patch vs intact history (not additive):','; '.join(key+' '+pt((q,'alone',key)) for key in list(COMBOS.values())[1:]))
            print('   Shapley       total            S credit           W credit            S only             W only')
            for k in ('K','K0','K1','V','V0','V1','P'):
                print('   '+k.ljust(10)+'  '.join(pt((q,b,k)) for b in ['SW','Scredit','Wcredit','S','W']))
            print('   mixture pp:', '; '.join(k+' '+pt((q,k)) for k in ('floor','budget','condCopy','vMass','cMass','viaFloor','viaAim','viaBudget')))
        print('   I contributions (LF ~):', '; '.join(k+' '+short(d['I',k][sel].mean(0)) for k in ('K','V','P','K0','K1','V0','V1')))
        if full:
            print(f'{tag}/{label} paired route CIs LF | ~ | LF minus ~')
            for key in akeys:print(f'   {str(key):<23} {show(a[key])}')
    # Differences of contrasts use the same resampled poems for both strata.
    diff=res['hasLF']['extra']-res['noLF']['extra']
    print(f'{tag} D1 hasLF minus noLF: {show(diff)}')
    print(f'{tag} D1 hasDotLF minus noDotLF: {show(res["hasDotLF"]["extra"]-res["noDotLF"]["extra"])}')
    print(f'{tag} LF D1 group split; share of total paired release, not site prevalence:')
    for group in ['noLF','hasLF','oneLF','multiLF','hasDotLF','bothPairs']:
        print(f'  {group} {float(100*d["extra"][groups[group],0].sum()/d["extra"][:,0].sum()):+.3f}%')
    print(f'{tag} scored estimates and CI half widths (pp):')
    a=res['all'];tests=[]
    for key,x in [('H1 D0',a['past']),('H2 availability gap',diff),('H3 S-W',a['H3']),('H4 P-(K+V)',a['H4'])]:
        tests.append(ci(x[:,0]));_,lo,hi=tests[-1]
        print(f'{tag} {key} {fmt(x[:,0])}; half width={(hi-lo)/2:.4f}')
    return tests, min(counts['noLF'],counts['hasLF']),float(a['extra'][0,0])

def verdict(a,b):
    ok=[];unresolved=False
    print('\nRegistered bars A: H1 >=1.0 pp H2 >=1.0 pp H3 >0 H4 >0; each lower>0, B point>0. H2 >=100 poems/group, H3/H4 positive D1 both sets.')
    for i,((est,lo,_),(check,_,_)) in enumerate(zip(a[0],b[0]),start=1):
        hit=(est>=1 if i<=2 else est>0) and lo>0 and check>0
        if i==2 and min(a[1],b[1])<100:unresolved=True;hit=False
        if i>=3 and min(a[2],b[2])<=0:hit=False
        ok.append(hit);print(f'H{i}:', 'UNRESOLVED' if i==2 and unresolved else ('PASS' if hit else 'MISS'))
    v='SUPPORTED' if all(ok) else ('PARTIALLY SUPPORTED' if any(ok) else 'REFUTED')
    print(f'D119 {v} {sum(ok)}/4' + (' (availability unresolved)' if unresolved else ''))

def main():
    global m,W,target,dot,tilde,newline,sign_vocab
    pre=hashes();print('D119 | start sha256',pre,flush=True);assert pre['model.safetensors']==PIN
    m=load(threads=1);W=m.W
    assert m.embed.device.type=='cpu' and m.embed.dtype==torch.float64 and torch.get_num_threads()==1
    print('D119 L0H0; L1H0 L1H1. CPU float64, threads=1, 128 dimensions, key halves=64, 384 vocabulary. Raw probabilities (no mask or temperature).')
    dot,tilde,newline=m.encode('。~\n');target=[newline,tilde]
    sign_vocab=torch.tensor([ch in '~。，？！\n ＊' for ch in m.vocab]);assert int(sign_vocab.sum())==8
    print('S sign rows',repr(m.decode(sign_vocab.nonzero().flatten())), 'W = all other rows')
    A=pages('A');B=pages('B')
    overlap=len(set(map(tuple,A.tolist())) & set(map(tuple,B.tolist())))
    print('A/B common full 80-query pages',overlap);assert overlap==0
    ma,da=collect('A',A);anchors(ma,da)
    for label,e in CHECKS.items():print(f'gate A {label}: {e:.6e}')
    a=report('A',ma,da);del ma,da
    stamp('A reported')
    mb,db=collect('B',B);b=report('B',mb,db)
    stamp('B reported')
    for label,e in CHECKS.items():print(f'gate cumulative {label}: {e:.6e}')
    print('max error across replay and algebra gates %.6e (<1e-9)'%max(CHECKS.values()))
    verdict(a,b)
    txt=poem(m,20261227);Path('poem.txt').write_text(txt+'\n',encoding='utf8')
    print('ritual stock poem, seed=20261227 (not analyzed)',repr(txt))
    post=hashes();print('D119 | end sha256',post);assert post==pre
    stamp('PASS gates, weights and preregistration unchanged; DONE')

if __name__=='__main__':
    with open('output.txt','w',encoding='utf8',buffering=1) as f,redirect_stdout(f):
        try:main()
        except Exception:
            traceback.print_exc(file=f);raise
