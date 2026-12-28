"""D140. Use dispatcher/dpy analyze.py in this folder.
No training, no generation in the tests. All model changes are transient.
"""
import sys
sys.dont_write_bytecode = True
import os, hashlib, json, random, itertools, math, copy, warnings
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from time import monotonic
warnings.filterwarnings('ignore', message='Failed to initialize NumPy')
RUN=Path(__file__).resolve().parent
assert RUN == Path.cwd()
sys.path.insert(0,str(RUN.parents[1]))
from tools.common import load, WDIR, poem
import torch

T0=monotonic()
D65=RUN.parent/'20261225-xmas-D65'/'recovered-corpus.jsonl'
WF=Path(WDIR)/'model.safetensors'
P=RUN/'PREREG.md'
F=RUN/'frames.txt'; B=RUN/'fillers.txt'
D90=RUN.parent/'20261225-burn-D90-v'/'brief.md'
PIN={WF:'7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90',
 D65:'ac2ad6ab07c19e7f55af7486afa2c21588f0d1c7c698b5de9c8711781d27c0af',
 D90:'283aa663954686f7290d1624f353333334d37aacc808f1653969e72dca4d557a',
 F:'42c055594a8adc6fad31a1f5202890f435edffb3f28f6d70cbbfb4c95e5a87e1',
 B:'08485b05fb307341948823dd9ffc7a9ace537eb03423747a327c6258b3ad270c',
 P:'6136b75db0688c168172d9e7a8459fe316b555fcc3b60e2a8d46f94dcf51878c'}
MODES=['stock','off','dilution','credit','matched-lag']
S,O,U,C,E=range(5)
EPS=1e-10
errors=defaultdict(float); counts=Counter()
orig_order=tuple(range(7))
orders=[(0,)+mid+(6,) for mid in itertools.permutations(range(1,6))]
DD=torch.float64


def say(*s): print(*s,file=receipt,flush=True)
def sha(b): return hashlib.sha256(b).hexdigest()
def gate(label,ok,*info):
    say('GATE',label,'PASS' if ok else 'FAIL',*info)
    if not ok: raise ValueError(label)

def check(name,val):
    x=float(torch.as_tensor(val).abs().max()) if isinstance(val,torch.Tensor) else abs(float(val))
    errors[name]=max(x,errors[name])
    assert x < 1e-8,(name,x)

def pins(tag):
    for path,exp in PIN.items():
        b=path.read_bytes()
        if path==P: b=b.split(b'## Deviations\n')[0]+b'## Deviations\n'
        gate(tag+' '+('D90-v' if path==D90 else path.name),sha(b)==exp,sha(b))
    say(tag,'PREREG full sha256',sha(P.read_bytes()))

def elapsed(msg):
    print(msg,round(monotonic()-T0,2),'seconds',flush=True)

def han(c): return '\u4e00'<=c<='\u9fff'
def bg(s): return Counter(zip(s,s[1:]))

def inputs():
    source=[json.loads(x) for x in D65.read_text().splitlines()]
    u,=[x for x in source if x['id']=='U160']
    lines=tuple(t for label,t in u['sentences'][5:])
    raw='\n'.join(lines)
    h=sha(raw.encode())
    say('D65 U160b',u['agent'],u['channel'],u['when'],'winter section; Hooke per card; D90-v selected supplementary X')
    gate('D90 text',h=='cd46ba254ca727fbbe22bc7be1090d5fc0dce09fa2325da34c49c6cc4833bdbf',h)
    assert lines[5][-2:]==lines[6][:2]=='歸來' and [len(x) for x in lines]==[5,5,5,5,6,7,7]
    assert all(map(han,''.join(lines)))
    counts0=Counter(c for c in raw if han(c) and c in m.id)
    say('source: line lengths',list(map(len,lines)),'Han',sum(map(han,raw)),'tokens after ~',len(raw),'IV',counts0.total(),'OOV',sum(han(c) and c not in m.id for c in raw),'first',len(counts0),'repeat',counts0.total()-len(counts0),'repeated types',dict((k,v) for k,v in counts0.items() if v>1))
    gate('IV count',counts0.total()==35)
    fr=[s.split() for s in F.read_text().splitlines()]
    pool=B.read_text().splitlines()
    assert len(set(pool))==len(pool) and all(5<=len(t)<=6 and all(han(c) and c in m.id for c in t) for t in pool)
    stems=[]; types=[]
    for x,y,a,b in fr:
        assert [len(x),len(y),len(a),len(b)]==[2,2,5,5] and len(set(x+y))==4 and not set(x+y)&set(a+b)
        assert all(han(c) and c in m.id for c in x+y+a+b)
        types.extend([x,y]); stems.extend(a+z+z+b for z in (x,y))
    flat=[''.join(c for _,piece in r['sentences'] for c in piece if han(c)) for r in source]
    hits=sum(any(w in t for t in flat) for w in stems)
    gate('fresh pair audit',len(set(types))==len(set(stems))==98 and types[-2]=='歸來' and hits==0,
         'frames',len(fr),'hinges',len(types),'D65 Han run hits',hits,'records',len(flat),'fillers',len(pool))
    say('F main',len(fr)-1,'blocks',len(types)-2,'different linked couplets + held-out bridge',fr[-1][:2])
    say('fresh example',fr[0][2]+fr[0][0],'/',fr[0][0]+fr[0][3],'crossed opener',fr[0][1]+fr[0][3])
    return lines,fr,pool

@dataclass
class Page:
    ids: list             # ~ plus raw text encoded
    cols: list            # canonical 40 Han slots -> target offsets on this page
    laglines: int
    first: list
    iv: list
    order: str


def pages(lines,perms,sep='\n'):
    """Line indices in `lines` are identities, not time; 5 (zero based) is always L, 6 is T."""
    assert len(lines)==7 and sum(map(len,lines))==40 and len(lines[5])==len(lines[6])==7
    raw0='~'+sep.join(lines)
    b0=bg(raw0); e0=bg(m.encode(raw0)); bag0=Counter(raw0)
    result=[]
    for p in perms:
        assert p[0]==0 and p[-1]==6 and sorted(p)==list(orig_order)
        raw='~'+sep.join(lines[i] for i in p); ids=m.encode(raw)
        assert len(ids)==47 and Counter(raw)==bag0 and bg(raw)==b0 and bg(ids)==e0
        counts['bags (raw + encoded)']+=1
        start={}; n=0
        for i in p:
            start[i]=n; n+=len(lines[i])+1
        cols=[start[i]+j for i in orig_order for j in range(len(lines[i]))]
        assert ''.join(raw[j+1] for j in cols)==''.join(lines) and cols[-7:]==list(range(39,46))
        iv=[ids[j+1]!=1 for j in cols]; first=[ids[j+1] not in ids[:j+1] for j in cols]
        result.append(Page(ids,cols,5-p.index(5),first,iv,''.join(str(k+1) for k in p)))
    return result


def edited(kind,targets=(),sources=()):
    """Independent forward control: mask slots or edit only the selected two pointer biases."""
    alt=copy.copy(m)
    def call(x,name,index):
        scores=m._scores(x,name,index)
        if name=='pointer':
            if kind=='off': scores.fill_(-math.inf)
            elif kind=='equal':
                for t,j in zip(targets,sources,strict=True):
                    scores[:,t,j]+=m.W['position.2'][t,t-2]-m.W['position.2'][t,j]
            else: raise ValueError(kind)
        return scores
    alt._scores=call
    return alt


def direct(page,z):
    queries=page.cols[33:35]; sources=[j+1 for j in page.cols[31:33]]
    same=edited('equal',queries,sources)
    v=same.forward(torch.tensor([page.ids[:-1]]))[0]
    for k,t in enumerate(queries): check('lag-bias edit',v[t,page.ids[t+1]]-z[E,33+k])
    for col in [0,6,22,31,32,33,34,36,39]:
        t=page.cols[col]; y=page.ids[t+1]; x=torch.tensor([page.ids[:t+1]])
        for a,net in [(S,m),(O,disabled)]:
            lp=net.forward(x)[0,-1]
            check('prefix '+MODES[a],lp[y]-z[a,col])
            check('prefix norm',lp.exp().sum()-1)
        counts['direct prefixes (both arms)']+=1
    counts['direct lag edits']+=2

@dataclass
class Batch:
    values: torch.Tensor # n x mode x 40; OOV excluded (zero); signs not in columns
    iv: torch.Tensor
    first: torch.Tensor
    gap: torch.Tensor
    short: torch.Tensor


def score(pp,examples=()):
    all_values=[]
    iv=torch.tensor([p.iv for p in pp]); first=torch.tensor([p.first for p in pp])&iv
    gaps=torch.tensor([p.laglines for p in pp]); short=[]
    # Unchanged model forward, retaining x at pointer time for the exact pre-copy vocabulary readout.
    reader=copy.copy(m); final=[]
    def spy(x,name,index):
        if name=='pointer': final.append(x)
        return m._scores(x,name,index)
    reader._scores=spy
    for k in range(0,len(pp),48):
        part=pp[k:k+48]; n=len(part)
        ids=torch.tensor([p.ids for p in part]); x=ids[:,:-1]; y=ids[:,1:]; L=x.shape[1]
        cols=torch.tensor([p.cols for p in part]); mask=iv[k:k+n]
        cache={}; lp=reader.forward(x,cache)
        assert len(final)==1
        off=(final.pop() @ m.unembed.T + m.W['bias'][:L]).log_softmax(-1)
        a=lp.gather(2,y.unsqueeze(-1)).squeeze(-1)
        b=off.gather(2,y.unsqueeze(-1)).squeeze(-1)
        check('stock normalization',lp.exp().sum(-1)-1)
        check('off normalization',off.exp().sum(-1)-1)
        cp=cache['copy']; g=cp.sum(2); v=torch.log1p(-g)
        hit=(x[:,None,:]==y[:,:,None]); mass=(cp*hit).sum(2)
        assert torch.isfinite(lp).all() and torch.isfinite(off).all() and (g<1).all()
        check('causal mask',cp.triu(1))
        credit=torch.log1p(mass/(b+v).exp())
        check('log mixture identity',a-b-v-credit)
        check('first credit',credit.gather(1,cols)[first[k:k+n]])
        # At the two opener predictions relocate just the aligned earlier slot's distance bias.
        q=cols[:,33:35]; j=cols[:,31:33]+1
        assert (q-j>=2).all() and ((q-j==2)==(gaps[k:k+n,None]==0)).all()
        pos=m.W['position.2']; rminus1=torch.expm1(pos[q,q-2]-pos[q,j])
        change=cp[torch.arange(n)[:,None],q,j]*rminus1
        matches=(x.gather(1,j)==y.gather(1,q))
        eq=a.clone(); eq.scatter_(1,q,(a.gather(1,q).exp()+change*matches).log()-torch.log1p(change))
        all_values.append(torch.stack([t.gather(1,cols)*mask for t in (a,b,v,credit,eq)],1))
        short.append((onestep[x,y].gather(1,cols)*mask).sum(1))
        counts['scored tokens incl separators']+=y.numel(); counts['pages']+=n
    z=torch.cat(all_values); short=torch.cat(short)
    check('sum mixture identity',z[:,S].sum(1)-z[:,O].sum(1)-z[:,U].sum(1)-z[:,C].sum(1))
    for i in examples: direct(pp[i],z[i])
    return Batch(z,iv,first,gaps,short)


def rank(v):
    # Ties counted in the tail. O is row 0, near, and part of the reference sets.
    return int((v>=v[0]-EPS).sum())


def stats(v,d):
    """Rows G A R D O all J W; applies to sums AND line-aligned contributions."""
    avg=v.mean(0); jo=v[d==0].mean(0); aw=v[d>0].mean(0)
    out=torch.stack([v[0]-avg,jo-avg,v[0]-jo,jo-aw,v[0],avg,jo,aw])
    check('G=A+R',out[0]-out[1]-out[2]); check('A=.8D',out[1]-.8*out[3])
    return out


def fmt(v,places=5): return ' '.join(f'{float(k):+.{places}f}' for k in v)
def ranks(v,d):
    return f'all={rank(v)}/{len(v)} J={rank(v[d==0])}/{int((d==0).sum())} W_at_least_O={int((v[d>0]>=v[0]-EPS).sum())}/{int((d>0).sum())}'

def file_receipt(name):
    t=Path(name).read_bytes(); say(name,'rows (ex header)',len(t.splitlines())-1,'sha256',sha(t))


def lyric(lines):
    say('\nL — D90-v re-extraction and exact positions. Totals in summed IV log-probability nats unless /IV. O original, J joined, W away.')
    pp=pages(lines,orders); q=score(pp,[0,1,60,119]); z=q.values; d=q.gap
    gate('120 exact',len(set(tuple(p.ids) for p in pp))==len(pp)==120 and all(int((d==k).sum())==24 for k in range(5)) and pp[0].order=='1234567','O',pp[0].order,'J',int((d==0).sum()),'W',int((d>0).sum()))
    check('one-step lyric',q.short-q.short[0])
    assert (q.iv==q.iv[0]).all() and (q.first.sum(1)==q.first[0].sum()).all()
    iv=int(q.iv[0].sum()); nfirst=int(q.first[0].sum()); rep=q.iv&~q.first
    tot=z.sum(-1); base=stats(tot,d); g,a,r,move,orig,avg,near,far=base
    pair=z[:,:,33:35].sum(-1); pstat=stats(pair,d)
    first=stats((z*q.first[:,None]).sum(-1),d)
    say('D90 anchor: IV',iv,'O NLL/IV',f'{-orig[S]/iv:.5f}','all NLL/IV',f'{-avg[S]/iv:.5f}',f'G/IV={g[S]/iv:+.5f} firstG/first={first[0,S]/nfirst:+.5f} tail={rank(tot[:,S])/len(pp):.6f}',ranks(tot[:,S],d))
    gate('D90 anchor',f'{g[S]/iv:+.5f}'=='+0.10559' and f'{first[0,S]/nfirst:+.5f}'=='+0.07911' and rank(tot[:,S])==1 and f'{-orig[S]/iv:.5f}'=='3.27066')
    say('Lyric IV targets',iv,'first',nfirst,'repeat',iv-nfirst,'first masks identical across orders',bool((q.first==q.first[0]).all()))
    slots=torch.arange(40)
    masks={'all':q.iv,'first':q.first,'repeat':rep,'pair':(slots>=33)&(slots<=34),'歸':slots==33,'來':slots==34,'other-repeat':rep&~((slots>=33)&(slots<=34)),'without-pair':(slots<33)|(slots>=35),'final-tail':slots>=35}
    say('per-arm contribution: label n G=O-all A=J-all R=O-J D=J-W then means O all J W; per-group G/n; rank counts ties against O.')
    for mode in [S,O,U,C,E]:
        for tag,mask in masks.items():
            mask=mask&q.iv; n=int(mask[0].sum()); assert (mask.sum(1)==n).all()
            v=(z[:,mode]*mask).sum(1); st=stats(v,d)
            say('L',MODES[mode],tag,n,fmt(st),f'G/n={st[0]/n:+.5f}',ranks(v,d) if mode in (S,O) else '')
    for mode in [S,O]:
        say('L',MODES[mode],'NLL/IV O all J W',fmt(-base[4:,mode]/iv),'gap/IV G A R D',fmt(base[:4,mode]/iv))
        say('L',MODES[mode],'original-minus-away total',f'{orig[mode]-far[mode]:+.5f}','perIV',f'{(orig[mode]-far[mode])/iv:+.5f}', 'J beats W fraction',f'{(tot[d==0,mode,None]>tot[d>0,mode]).double().mean():.5f}')
        for gap in range(5):
            ii=d==gap; zh=z[ii,mode,33:35]
            say('L distance',MODES[mode],'intervening',gap,'orders',int(ii.sum()),'NLL/IV',f'{-tot[ii,mode].mean()/iv:.5f}','Pmean(歸,來|歸)',fmt(zh.exp().mean(0),7),'mean log pair',f'{zh.sum(1).mean():+.5f}')
        for tag,ii in [('O',torch.arange(len(pp))==0),('J',d==0),('W',d>0)]:
            zh=z[ii,mode,33:35]
            say('L probs',MODES[mode],tag,'arithmetic P(歸),P(來|歸)',fmt(zh.exp().mean(0),7),'percent',' '.join(f'{v*100:.4f}%' for v in zh.exp().mean(0)), 'mean log pair',f'{zh.sum(1).mean():+.5f}')
    say('L pointer difference G A R D, all',fmt(base[:4,S]-base[:4,O]),'pair',fmt(pstat[:4,S]-pstat[:4,O]))
    say('L pair D: stock off dilution credit lag-matched',fmt(pstat[3]),'stock minus off',f'{pstat[3,S]-pstat[3,O]:+.5f}')
    say('L pair D: split by reopening position, stock off dilution credit lag-matched')
    for j,c in [(33,'歸'),(34,'來')]: say(c,fmt(stats(z[:,:,j],d)[3]))
    say('L conditional share A_total/G_total',f'{a[S]/g[S]:.5f} = {100*a[S]/g[S]:.2f}%', 'A_pair/G_total',f'{pstat[1,S]/g[S]:.5f} = {100*pstat[1,S]/g[S]:.2f}%', 'residual R/G',f'{100*r[S]/g[S]:.2f}%')
    say('L share G on first',f'{100*first[0,S]/g[S]:.2f}%', 'on repeated',f'{100*(g[S]-first[0,S])/g[S]:.2f}%', 'on pair',f'{100*pstat[0,S]/g[S]:.2f}%', 'off G/stock G',f'{100*g[O]/g[S]:.2f}%')
    say('L by source line: G A R D (stock, then off)')
    slotdata=stats(z,d)
    with open('lyric_slots.tsv','w') as f:
        print('line\tslot\tid\tfirst_in_original\tarm\tG\tA\tR\tD\tO\tall\tJ\tW',file=f)
        ix=0
        for line,t in enumerate(lines,1):
            v=slotdata[:,:,ix:ix+len(t)].sum(2)
            say('L line',line,fmt(v[:4,S]),fmt(v[:4,O]))
            for col,ch in enumerate(t,1):
                if ch in m.id:
                    for mode,arm in enumerate(MODES): print(line,col,m.id[ch],int(q.first[0,ix]),arm,*[f'{x:.10f}' for x in slotdata[:,mode,ix]],sep='\t',file=f)
                ix+=1
    assert ix==40
    with open('lyric_orders.tsv','w') as f:
        print('order gap arm total first repeat hinge1 hinge2 tail'.replace(' ','\t'),file=f)
        for i,p in enumerate(pp):
            for a0,arm in enumerate(MODES):
                v=z[i,a0]; vals=[tot[i,a0],v[q.first[i]].sum(),v[rep[i]].sum(),v[33],v[34],v[35:].sum()]
                print(p.order,p.laglines,arm,*[f'{x:.10f}' for x in vals],sep='\t',file=f)
    file_receipt('lyric_orders.tsv'); file_receipt('lyric_slots.tsv')
    tests=[bool(a[S]>=.5*g[S]),bool(pstat[1,S]>=.5*g[S])]
    verdict=['REFUTED','MIXED','SUPPORTED'][sum(tests)]
    say('L majority-hinge 0.50 bars',tests,verdict,'positive local',bool(pstat[3,S]>0),'material >=0.10',bool(pstat[3,S]>=.10))
    elapsed('L exact complete')
    return verdict,q


def lyric_controls(lines,fr,q):
    say('\nL edit check. G here denotes the word 歸來 in a two-letter cell code, Q its replacement. Each cell keeps its own bigrams.')
    gs=[h for row in fr for h in row[:2] if set(h).isdisjoint(''.join(lines))][:12]
    assert len(gs)==len(set(gs))==12
    say('L replacements',len(gs),*gs)
    allstats=[]; ranks0=[]; ranks1=[]; d=q.gap
    for num,h in enumerate(gs):
        todo=[]
        for x,y in [('歸來',h),(h,'歸來'),(h,h)]:
            text=lines[:5]+(lines[5][:-2]+x,y+lines[-1][2:])
            todo.extend(pages(text,orders))
        b=score(todo,[7,128,359] if not num else [])
        assert (b.gap==d.repeat(3)).all() and (b.iv==q.iv.repeat(3,1)).all()
        check('one-step lyric edits',b.short.view(3,120)-b.short.view(3,120)[:,:1])
        z=torch.cat([q.values[None],b.values.view(3,120,5,40)])
        # cross within each individual ordering; all pre-final terms should cancel
        inter=(z[0]+z[3]-z[1]-z[2])/2
        check('L pre-final cancellation',inter[:,:,:33])
        z=torch.cat([z,inter.unsqueeze(0),((z[1]+z[2])/2).unsqueeze(0)])
        st=torch.stack([stats(v,d) for v in z])
        allstats.append(st)
        v=z[:4].sum(-1)
        ra=torch.tensor([[rank(t[:,mode]) for mode in (S,O)] for t in v]); ranks0.append(ra)
        rj=torch.tensor([[rank(t[d==0,mode]) for mode in (S,O)] for t in v]); ranks1.append(rj)
        say('L edit',h,'stock rank of O (GG,GQ,QG,QQ) all',*ra[:,S].tolist(),'J',*rj[:,S].tolist(),'interaction A page pair',fmt([st[4,1,S].sum(),st[4,1,S,33:35].sum()]))
    a=torch.stack(allstats).mean(0); ra=torch.stack(ranks0); rj=torch.stack(ranks1)
    for mode in [S,O]:
        for j,code in enumerate(['GG','GQ','QG','QQ','interaction','unlinked']):
            st=a[j,:4,mode]; v=st.sum(1); pair=st[:,33:35].sum(1)
            say('L average',MODES[mode],code,'page G A R D',fmt(v),'pair G A R D',fmt(pair))
        for label,cols in [('unlinked',[1,2]),('other linked',[3])]:
            r=ra[:,cols,mode].flatten(); j=rj[:,cols,mode].flatten()
            say('L edits',MODES[mode],label,'n',len(r),'O rank 1 all',f'{int((r==1).sum())}/{len(r)}','range',int(r.min()),int(r.max()),'rank 1 joined',f'{int((j==1).sum())}/{len(j)}','range',int(j.min()),int(j.max()))
    elapsed('L edits complete')


def backgrounds(fr,pool):
    rng=random.Random(14020261227); out=[]
    with open('backgrounds.tsv','w') as f:
        print('block\tversion\tlead\tf1\tf2\tf3\tf4\tanchor_prefix',file=f)
        for r,(x,y,_,_) in enumerate(fr,1):
            h=set(x+y); group=[]
            pick=lambda length:[t for t in pool if len(t)==length and h.isdisjoint(t)]
            prefix=next(t for t in ['還記得','我曾見','你問我','誰在唱','月下有'] if h.isdisjoint(t))
            for j in range(3):
                lead,*inter=rng.sample(pick(5),4); inter+=rng.sample(pick(6),1); rng.shuffle(inter)
                group.append(((lead,*inter),prefix))
                print(r,j+1,lead,*inter,prefix,sep='\t',file=f)
            assert len(set(group))==3
            out.append(group)
    file_receipt('backgrounds.tsv')
    return out


def delta(t):
    # Shape [block,background,close,open,number intervening, ...]. Mean over backgrounds within block.
    dv=(t[:,:,:,:,0]-t[:,:,:,:,1:].mean(4)).mean(1)
    L=(dv[:,0,0]+dv[:,1,1])/2
    N=(dv[:,0,1]+dv[:,1,0])/2
    return torch.stack([L,N,L-N],dim=1),dv


def ci(vec):
    assert vec.shape==(48,)
    b=(bsw@vec).sort().values
    lo,hi=torch.quantile(b,torch.tensor([.025,.975],dtype=DD))
    return float(lo),float(hi)


def summary(vec):
    a,b=ci(vec)
    return f'{vec.mean():+.5f} [{a:+.5f}, {b:+.5f}] positive={int((vec>EPS).sum())}/{len(vec)}'


def fresh(fr,bgs,test):
    say('\nF',test,'— D = adjacent minus equally weighted far positions. Sum log score difference, nats, not divided by number of targets.')
    pp=[]; nbg=3 if test=='main' else 1
    perms=[]
    for k in range(5):
        mid=[1,2,3,4]; mid.insert(4-k,5); perms.append((0,*mid,6))
    sep='又' if test=='nonbreak' else '\n'
    for (x,y,a,b),group in zip(fr,bgs,strict=True):
        assert sep not in set(x+y)
        for bg0,pfx in group[:nbg]:
            for h,other in [(x,y),(y,x)]:
                lead=pfx+other if test=='anchored' else bg0[0]
                for t in (x,y):
                    lines=(lead,*bg0[1:],a+h,t+b)
                    prior=sep.join(lines[:-1])+sep
                    assert all(prior.count(c)==1 for c in h)
                    available=(h==t or test=='anchored')
                    assert all(prior.count(c)==int(available) for c in t)
                    assert (prior.count(t)>0)==available
                    pp+=pages(lines,perms,sep)
    q=score(pp,[0,2,9,len(pp)-1]); shape=(len(fr),nbg,2,2,5)
    assert (q.gap.reshape(shape)==torch.arange(5)).all() and q.iv.all()
    z=q.values.reshape(*shape,5,40)
    short=q.short.reshape(shape)
    check('one-step '+test,short-short[...,:1]); sh,_=delta(short)
    check('zero interaction '+test,sh)
    planted=short.clone(); planted[:,:,0,0,0]+=.1; planted[:,:,1,1,0]+=.1
    pl,_=delta(planted); check('planted '+test,pl[:,2]-.1)
    gate(test+' crossings',len(pp)==len(fr)*nbg*4*5,'pages',len(pp),'backgrounds',nbg,'blocks incl bridge',len(fr),'one-token D and interaction max',f'{sh.abs().max():.3g}','planted 0.10 recovered',f'{pl[:,2].mean():.5f}')
    # Before the final line, changing just its future wording cannot influence the earlier scores.
    check('pre-final causality '+test,z[:,:,:,0,:,:,:33]-z[:,:,:,1,:,:,:33])
    allv,bd=delta(z); check('pre-final cancellation '+test,allv[:,2,:,:33])
    locs={'pair':slice(33,35),'start':slice(33,34),'completion':slice(34,35),'tail':slice(35,40),'final':slice(33,40),'whole':slice(0,40)}
    main=allv[:-1]; lens=main[:,:,:,33:35].sum(-1)
    for name,sl in locs.items():
        totals=main[:,:,:,sl].sum(-1)
        for mode in (range(5) if name in ('pair','start','completion') else [S,O]):
            t=totals[:,:,mode]; l,n,i=t.T
            say('F',test,name,MODES[mode],'linked',summary(l),'unlinked',summary(n),'interaction',summary(i))
    v=lens[:,2,S]; off=lens[:,2,O]; equal=lens[:,2,E]; link=lens[:,0,S]
    net=main[:,2,S,33:].sum(1)
    say('F',test,'pair stock-off interaction',summary(v-off),'matched-lag drop',summary(v-equal))
    if abs(v.mean())>1e-5:
        say('F',test,'pair direct pointer share',f'{(1-off.mean()/v.mean())*100:.2f}%','matched-lag drop/stock',f'{(1-equal.mean()/v.mean())*100:.2f}%','exp(stock interaction)',f'{v.mean().exp():.5f}')
    if test=='main':
        for mode in [S,O,E]:
            for k in range(5):
                p=z[:-1,:,:,:,k,mode,33:35].sum(-1).mean(1)
                pair=(p[:,0,0]+p[:,1,1])/2; no=(p[:,0,1]+p[:,1,0])/2
                say('F main distance',MODES[mode],k,'pair linked/unlinked mean log P',fmt([pair.mean(),no.mean()]))
        # Split credit also by recurrence on the whole IV page, respecting each permutation's own prefix.
        for label,sel in [('first',q.first),('repeat',~q.first)]:
            part,_=delta((z*sel.reshape(*shape,1,40)).sum(-1))
            for mode in (S,O): say('F main whole',label,MODES[mode],'linked unlinked interaction',fmt(part[:-1,:,mode].mean(0)))
        say('F main bridge EXCLUDED from main scores. Pairs D on 歸來/遠去 held-out frame: linked 歸來-only, crossed 歸來→遠去, 遠去→歸來, 遠去-only, interaction')
        for mode in [S,O,E]:
            for label,sl in locs.items():
                cell=bd[-1,:,:,mode,sl].sum(-1).flatten()
                say('F bridge',MODES[mode],label,fmt(cell),f'{allv[-1,2,mode,sl].sum():+.5f}')
        say('F main inference 95% percentile 10000 frame bootstraps seed 140527; SE and rough detectable at 80%, two-sided 5%: 2.80*SE, not population inference')
        sd=float(v.std()); se=sd/math.sqrt(len(v))
        say('F main interaction block SD',f'{sd:.5f}','SE',f'{se:.5f}','rough scale',f'{2.8*se:.5f}','SD units',f'{2.8/math.sqrt(len(v)):.5f}')
        say('F main interaction range',fmt([v.min(),v.median(),v.max()]),'min lower-middle max')
        a,b=ci(v); yes=[bool(link.mean()>0),bool(v.mean()>=.10 and a>0),bool((v>EPS).sum()>len(v)//2)]
        verdict='SUPPORTED' if all(yes) else ('REFUTED at 0.10' if b<.10 else 'UNRESOLVED')
        pointer=all(yes) and bool((v-off).mean()>=.5*v.mean() and ci(v-off)[0]>0)
        say('F 0.10 pair generic tests',yes,verdict,'pointer-led',pointer,'positive whole last-line interaction',bool(net.mean()>0))
    else: verdict=None
    file='fresh_'+test+'.tsv'
    with open(file,'w') as f:
        print('block\tX\tY\tpart\tarm\tDxx\tDxy\tDyx\tDyy\tlinked\tunlinked\tinteraction',file=f)
        for j,(x,y,a,b) in enumerate(fr):
            for label,sl in locs.items():
                for mode,arm in enumerate(MODES):
                    cell=bd[j,:,:,mode,sl].sum(-1).flatten(); dif=allv[j,:,mode,sl].sum(-1)
                    print(j+1,x,y,label,arm,*[f'{t:.10f}' for t in torch.cat([cell,dif])],sep='\t',file=f)
    file_receipt(file); elapsed('F '+test+' complete')
    d0,_=delta(z[:-1,:1]); return verdict,d0[:,2,S,33:35].sum(-1)


@torch.inference_mode()
def main():
    global m,disabled,onestep,bsw
    say('D140 | Two Moons | EIM-1 | 2026-12-27 | runner-astra | D65 U160b | D90-v | D76 D77')
    pins('start'); say('analyze.py sha256',sha(Path(__file__).read_bytes()))
    try: m=load(threads=1)
    except Exception as exc:
        say('blocked: model load',repr(exc)); raise
    gate('CPU one thread float64',torch.get_num_threads()==1 and m.embed.device.type=='cpu' and m.embed.dtype==DD,
         'threads',torch.get_num_threads(),'nice',os.nice(0),'torch',torch.__version__,'device',m.embed.device,'dtype',m.embed.dtype)
    gate('alphabet',len(m.vocab)==384 and m.encode('~＊')==[0,1] and all(c in m.id for c in '\n歸來又') and m.c['period']==128,'vocabulary',len(m.vocab),'period',m.c['period'])
    disabled=edited('off')
    lines,fr,pool=inputs(); bgs=backgrounds(fr,pool)
    onestep=m.forward(torch.arange(len(m.vocab))[:,None])[:,0,:]
    say('Stock: native unmasked log probability; off: vocabulary logits alone; dilution=log(1-g); credit=log(1+copy/vocabulary contribution).')
    say('matched-lag: treat only the aligned closing slots as having position.2 lag 2 at the two opener queries; no other change.')
    say('Fresh backgrounds seed 14020261227. No additional membership test. IV gaps positive in favor of original or near ordering.')
    verdict,q=lyric(lines)
    lyric_controls(lines,fr,q)
    rng=torch.Generator().manual_seed(140527)
    ix=torch.randint(48,(10000,48),generator=rng)
    bsw=torch.zeros(10000,48,dtype=DD).scatter_add_(1,ix,torch.ones_like(ix,dtype=DD))/48
    newer,src=fresh(fr,bgs,'main')
    say('F first background paired subset (for secondary comparisons) stock pair interaction',summary(src))
    for label in ['anchored','nonbreak']:
        _,test=fresh(fr,bgs,label)
        say('F paired comparison: newline main minus',label,'interaction (background 1 only)',summary(src-test))
    say('\nAudit maxima');
    for label,x in sorted(errors.items()): say('max',label,f'{x:.6g}')
    for label,x in counts.items(): say('count',label,x)
    gate('coverage: raw and encoded bigrams incl ~, finite and normalized, mixture, masks, prefix, matched-lag, null and planted controls',
         counts['bags (raw + encoded)']==counts['pages']==120*(1+12*3)+49*4*5*(3+1+1) and counts['direct prefixes (both arms)']>0 and max(errors.values())<1e-8,
         'max error',f'{max(errors.values()):.6g}','tolerance 1e-8')
    t=poem(m,seed=20261227,n=80,temperature=.85,prompt='~')
    Path('poem.txt').write_text(t+'\n')
    say('poem.txt stock ~ seed 20261227 length 80 temp 0.85 outside all tests',sha(Path('poem.txt').read_bytes()))
    pins('end')
    say('VERDICT majority-hinge',verdict,'/ fresh generic',newer)
    say('END all gates PASS, seconds',round(monotonic()-T0,2))
    elapsed('All gates PASS: '+verdict+' / '+newer)


if __name__=='__main__':
    with open('output.txt','w',encoding='utf8') as receipt:
        main()
