"""D91: run from this directory with the campaign dpy wrapper. See PREREG.md.
No output-side edits. KV batching follows the D30/D47 pattern, with a reusable
fixed prefix for the subject interventions. Receipts and logs stay local.
"""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import copy
import csv
import gzip
import hashlib
import json
import os
import resource
import time
from datetime import datetime

RUN = Path(__file__).resolve().parent
assert Path.cwd() == RUN
sys.path.insert(0, str(RUN.parents[1]))
from tools.common import WDIR, load, poem
from daughter import rms_norm
import torch

torch.set_grad_enabled(False)
torch.set_num_interop_threads(1)
torch.set_num_threads(1)
F = torch.float64
BSEED, N, R, NC, PER, LEN, TEMP, BOOT = 91000001, 1024, 96, 256, 39, 80, 0.85, 2000
SHA = '7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
FILE = Path(WDIR) / 'model.safetensors'
START = time.monotonic()
OUT = open('output.txt','w', encoding='utf-8', buffering=1)

def log(*a):
    print(*a, file=OUT)

def stamp(text):
    line = f'{datetime.now().astimezone().isoformat(timespec="seconds")} elapsed={time.monotonic()-START:.1f}s cpu={time.process_time():.1f}s {text}'
    print(line, flush=True)
    log(line)

def gate(ok, what):
    log(f'gate: {what}:', 'PASS' if ok else 'BLOCKED')
    if not ok:
        raise RuntimeError(what)

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def rng(seed):
    return torch.Generator().manual_seed(seed)

def unit(x):
    return x / x.norm(dim=-1, keepdim=True)

def dot(a,b):
    return (a*b).sum(-1)

def q(x,f):
    return torch.quantile(x.double(),f).item()

stamp('D91 — steering who speaks | 20261225-burn-D91 | daughter-eim1 | D03 input PC2, D30 subject contrast')
LOCK = sha('PREREG.md')
log('PREREG.md sha256 at start', LOCK, 'analyze.py',sha('analyze.py'))
ORIGINAL = sha(FILE)
gate(ORIGINAL == SHA, 'start weights sha256 '+ORIGINAL)
m = load(threads=1)
W, E, U, voc, ID = m.W, m.embed, m.unembed, m.vocab, m.id
I, Y, AI, TILDE, STAR = m.encode('我你愛~＊')
WID, V = m.c['width'], m.c['vocab']
H = WID // 2
ROOT = WID**.5
HEADS = [[f'layers.{l}.heads.{i}' for i in range(2)] for l in range(2)]
NAMES = HEADS[0] + HEADS[1] + ['pointer']
WT = {n:a.T.contiguous() for n,a in W.items()}
gate(E.device.type=='cpu' and E.dtype==F and torch.get_num_threads()==1 and (WID,V,STAR)==(128,384,1), f'CPU {E.dtype} threads={torch.get_num_threads()} torch={torch.__version__} nice={os.nice(0)} width={WID} vocab={V} mask={STAR}')
log(f'seeds {BSEED}..{BSEED+N-1}, N={N}, A+C={NC}, direction contests A+B={R} C={NC}, bootstrap={BOOT} paired seeds CI=95%, {PER} per family, temperature={TEMP}, new samples={LEN}, starter=~, prompt excluded')
log('All probability outcomes include temperature and mask. pct=percent, pp=percentage points, KL in nats. Plus means toward 我. No output edits.')
CORE = '妳你她我他汝吾們'
COREIDS = m.encode(CORE)
Z = E[COREIDS] - E[COREIDS].mean(0)
_, singular, axes = torch.linalg.svd(Z,full_matrices=False)
axes = axes * torch.sign(axes @ Z[CORE.index('我')])[:,None]
reg, v = axes[0], axes[1]
scores = Z @ v
margin = ((scores[[CORE.index(c) for c in '我吾']].min()-scores[[CORE.index(c) for c in '你妳汝']].max())/(scores.max()-scores.min())).item()
share = 100*(singular[1].square()/singular.square().sum()).item()
modern = unit(E[I]-E[m.encode('你妳')].mean(0))
classic = unit(E[ID['吾']]-E[ID['汝']])
centroid = unit(E[m.encode('我吾')].mean(0)-E[m.encode('你妳汝')].mean(0))
transfer = float(modern@classic)
log('D03 matched geometry:',CORE,'PC2 scores',*(f'{x:+.5f}' for x in scores))
gate((round(share,1),round(margin,3),round(transfer,3))==(24.4,.746,.582), f'D03 PC2 {share:.1f}% margin {margin:.3f} transfer {transfer:.3f}')
DIFF = E[I]-E[Y]
g = float(DIFF@v)
tag = W['input.meaning'][:,2:4] @ (W['descriptors'][2:4,I]-W['descriptors'][2:4,Y])
word = W['input.word'][:,I]-W['input.word'][:,Y]
role = g*v
moved = (E-E[COREIDS].mean(0))@v
log(f'PC2 natural 我−你 gap g={g:.6f}, primary ±0.25g = ±{.25*g:.6f}, half ±0.125g = ±{.125*g:.6f}; median embedding norm={q(E.norm(dim=1),.5):.6f}, gap cosine={float(unit(DIFF)@v):.6f}, tag cosine={float(unit(tag)@v):.6f}')
log(f'PC2 score all types [{moved.min():.5f},{moved.max():.5f}], across {V} types new out-of-range fraction at + {float(((moved+.25*g)>moved.max()).double().mean()):.5f} at − {float(((moved-.25*g)<moved.min()).double().mean()):.5f}')
log('PC2 projected gap parts: '+ ' '.join(f'{name}={float(piece@v):.6f}' for name,piece in [('tag2-3',tag),('word',word),('remainder',DIFF-tag-word)]))
log('2/3 raw entries 我 你:',W['descriptors'][2:4,[I,Y]].tolist())
gate(g>0 and abs(float(v.norm())-1)<1e-10 and (W['descriptors'][2,I]>.3) and (W['descriptors'][3,Y]>.3),'orientation, unit length and tags 2/3')

# Random banks decided without looking at outputs. No projection out of PC2.
def banks():
    gauss = unit(torch.randn(PER,WID,dtype=F,generator=rng(910601)))
    pool = [k for k,c in enumerate(voc) if c not in CORE+'君~＊。，？！\n ']
    choices = [[k for k in pool if abs(k-u)<=20] for u in COREIDS]
    gen = rng(910602)
    idx=[]
    while len(idx)<PER:
        row = [a[int(torch.randint(len(a),(),generator=gen))] for a in choices]
        if len(set(row))==len(row): idx.append(row)
    X = E[torch.tensor(idx)]
    standin = torch.linalg.svd(X-X.mean(1,keepdim=True),full_matrices=False).Vh[:,1]
    gate(float((torch.cat((gauss,standin)).norm(dim=-1)-1).abs().max())<1e-10, 'unit controls Gaussian 910601, stand-in PC2 910602')
    return [('gauss',k,u,'-') for k,u in enumerate(gauss)]+[('standin',k,u,m.decode(idx[k])) for k,u in enumerate(standin)]

CONTROLS = banks()

def probabilities(lp):
    lp[..., STAR] = -torch.inf
    return (lp/TEMP).softmax(-1)

def mix(logits,ps,ids):
    both = torch.cat((logits,ps),-1).softmax(-1)
    dest = ids if logits.ndim==2 else ids[:,None,:].expand(-1,ids.shape[1],-1)
    prob = both[...,:V].scatter_add(-1,dest,both[...,V:])
    return probabilities(prob.log())

def read(ids, table=E, embedded=None, floor=False):
    # Full matrix fixed-prefix reader. The optional 'embedded' is positional, not an ID change.
    x = table[ids] if embedded is None else embedded
    for l,hnames in enumerate(HEADS):
        h, add = rms_norm(x),0
        for i,name in enumerate(hnames):
            att = m._scores(h,name,i).softmax(-1)
            add = add + att @ (h @ WT[name+'.v']) @ WT[name+'.o']
        x = x + add
        x = x + (rms_norm(x) @ WT[f'layers.{l}.first']).relu() @ WT[f'layers.{l}.second']
    x = rms_norm(x)
    logits = x @ U.T + W['bias'][:ids.size(1)]
    p = mix(logits,m._scores(x,'pointer',2),ids)
    return (p,probabilities(logits)) if floor else p

class Cache:
    """Reusable prefix. Each t writes the right half of key t and the left of t+1."""
    def __init__(self,b,n):
        self.k = {a:torch.zeros(b,n+1,WID,dtype=F) for a in NAMES}
        self.v = {a:torch.empty(b,n,WID,dtype=F) for a in NAMES[:-1]}
    def score(self,x,a,i,t):
        k = x @ WT[a+'.k']
        K = self.k[a]
        K[:,t+1,:H] = k[:,:H]
        K[:,t,H:] = k[:,H:]
        query = x @ WT[a+'.q']
        return (K[:,:t+1] @ query.unsqueeze(2)).squeeze(-1)/ROOT + W[f'position.{i}'][t,:t+1]
    def step(self,x,ids,t,last='both'):
        for l,hnames in enumerate(HEADS):
            h,add = rms_norm(x),0
            for i,name in enumerate(hnames):
                att = self.score(h,name,i,t).softmax(-1)
                vals = self.v[name]
                vals[:,t] = h @ WT[name+'.v']
                add = add + (att[:,None] @ vals[:,:t+1])[:,0] @ WT[name+'.o']
            x = x + add
            x = x + (rms_norm(x) @ WT[f'layers.{l}.first']).relu() @ WT[f'layers.{l}.second']
        x = rms_norm(x)
        ps = self.score(x,'pointer',2,t)
        if last=='none': return
        logits = x @ U.T + W['bias'][t]
        p = mix(logits,ps,ids[:,:t+1])
        if last=='p': return p
        return p,probabilities(logits)

def batch(table,seeds):
    states=[rng(s) for s in seeds]
    b=len(seeds)
    ids=torch.full((b,LEN+1),TILDE,dtype=torch.long)
    buf=Cache(b,LEN)
    for t in range(LEN):
        p=buf.step(table[ids[:,t]],ids,t,'p')
        ids[:,t+1] = torch.cat([torch.multinomial(row,1,generator=gen) for row,gen in zip(p,states)])
    return ids

def write(table,n):
    return torch.cat([batch(table,range(BSEED+k,BSEED+min(k+R,n))) for k in range(0,n,R)])

P,M = E+.25*role,E-.25*role
STOCK = write(E,N)
log('Stock first seed',BSEED,'JSON',json.dumps(m.decode(STOCK[0]),ensure_ascii=False))
for label,table in [('stock',E),('PC2+',P),('PC2-',M)]:
    other = copy.copy(m)
    other.embed = table
    ids=STOCK[:5,:LEN]
    expected = probabilities(other.forward(ids))
    actual = read(ids,table)
    buf = Cache(len(ids),LEN)
    cached=torch.stack([buf.step(table[ids[:,t]],ids,t,'p') for t in range(LEN)],1)
    err = float((actual-expected).abs().max())
    err2 = float((cached-expected).abs().max())
    matches = sum(m.decode(r)==poem(other,BSEED+i) for i,r in enumerate(batch(table,[BSEED,BSEED+1])))
    gate(max(err,err2)<1e-10 and matches==2, f'{label} vs stock method fixed={err:.3g} cached={err2:.3g} max abs probability; generate exact={matches}/2')
ritual = poem(m,20261225)
Path('poem.txt').write_text(ritual,encoding='utf-8')
log('ritual stock seed 20261225 not analyzed:',json.dumps(ritual,ensure_ascii=False))
del actual, expected, cached, buf
stamp('forward gates complete')

# Seed-level sufficient statistics. Columns are expected or actual counts [我,你].
def counts(ids):
    return (ids[:,1:,None]==torch.tensor([I,Y])).sum(1).double()

def s(a):
    return 100*a[...,0]/a.sum(-1)

def S(a):
    return float(s(a.sum(0)))

def contrast(pair):
    return S(pair[0])-S(pair[1])

def ci(x):
    return f'[{q(x,.025):+.3f}, {q(x,.975):+.3f}]'

def describe(a):
    mean=a.mean(0)
    return f'我={mean[0]:.4f} 你={mean[1]:.4f} both={mean.sum():.4f} S={S(a):.3f}% totals={a[:,0].sum():.4f}/{a[:,1].sum():.4f}'

def ab_summary(name,zero,arms,seed):
    plus,minus=arms
    n=len(zero)
    idx=torch.randint(n,(BOOT,n),generator=rng(seed))
    dp=s(plus[idx].sum(1))-s(minus[idx].sum(1))
    de=(plus-minus)[idx].mean(1)
    d=contrast(arms)
    log(f'{name} count per {LEN} and pooled 我 share of pair, n={n}')
    for tag_,a in [('minus',minus),('stock',zero),('plus',plus)]: log(f'{name} {tag_:5s} {describe(a)}')
    log(f'{name} D(+ minus −)={d:+.3f} pp 95% CI {ci(dp)}; Δ我={(plus-minus)[:,0].mean():+.4f} {ci(de[:,0])}, Δ你={(plus-minus)[:,1].mean():+.4f} {ci(de[:,1])}')
    order=min(S(plus),S(minus))<S(zero)<max(S(plus),S(minus))
    mass=min(plus.sum(),minus.sum())/zero.sum()
    log(f'{name} halves {contrast([a[:n//2] for a in arms]):+.3f} {contrast([a[n//2:] for a in arms]):+.3f} pp, first {R}={contrast([a[:R] for a in arms]):+.3f} pp, stock between={order}, minimum pair retention={mass:.4f}')
    return abs(d)>=5 and order and float(mass)>=.5 and q(dp,.025)*q(dp,.975)>0

AIDS = STOCK[:NC,:LEN]

def fixed(table,ids=AIDS, floor=False):
    pieces=[read(seq,table,floor=floor) for seq in ids.split(32)]
    if floor: return tuple(torch.cat(x) for x in zip(*pieces))
    return torch.cat(pieces)

def acount(p):
    return p[:,:,[I,Y]].sum(1)

def afirst(table):
    return torch.cat([acount(read(x,table)) for x in AIDS[:R].split(32)])

def costs(p0,p):
    # p[star] is zero in all arms. TV outside the pair uses unrenormalized absolute mass.
    delta=(p0-p).abs()
    tv=delta.sum(-1)*.5
    kl=(p0*(p0.clamp_min(1e-300).log()-p.clamp_min(1e-300).log())).sum(-1)
    out=tv-.5*delta[:,:,[I,Y]].sum(-1)
    return f'KL(stock||arm)={kl.mean():.5f} TV={tv.mean():.5f} TV_outside_pair={out.mean():.5f}'

def a_analysis():
    log('\nA: fixed-prefix expected counts, cost, and descriptive tests')
    full=[]; off=[]
    for label,table in [('stock',E),('plus',P),('minus',M)]:
        fp,fo=fixed(table,floor=True)
        full.append(fp); off.append(acount(fo))
        log('A cost',label,costs(full[0],fp))
        del fo
    zero,plus,minus=map(acount,full)
    pre=ab_summary('A',zero,(plus,minus),910701)
    log('A pointer off stock/plus/minus',*(f'{S(a):.3f}%' for a in off),f'D={contrast(off[1:]):+.3f} pp')
    none=((AIDS==I)|(AIDS==Y)).cumsum(1)==0
    for name,mask in [('neither seen',none),('after 愛',AIDS==AI),('after ~',AIDS==TILDE),('current 我/你',(AIDS==I)|(AIDS==Y)),('other current',(AIDS!=I)&(AIDS!=Y))]:
        aa=[a[mask][:,[I,Y]] for a in full]
        log(f'A {name} steps={int(mask.sum())} S stock/plus/minus',*(f'{S(a):.3f}%' for a in aa),f'D={contrast(aa[1:]):+.3f} pp')
    dvec=(full[1]-full[2]).mean((0,1))*LEN
    order=dvec.abs().argsort(descending=True)[:14]
    log('A largest mean changes/80 (+ vs −):',' '.join(f'{voc[k]!r}:{dvec[k]:+.4f}' for k in order))
    del full,fp
    ispair=torch.zeros(V,1,dtype=F); ispair[[I,Y]]=1
    for name,u,mask in [('half-dose PC2',v/2,1),('PC1',reg,1),('centroid',centroid,1),('modern',modern,1),('classical',classic,1),('tag2-3',unit(tag),1),('only 我你',v,ispair),('except 我你',v,1-ispair)]:
        ab=[torch.cat([acount(read(x,E+sign*.25*g*u*mask)) for x in AIDS.split(32)]) for sign in (1,-1)]
        log(f'A {name}: cos_with_PC2={float(unit(u)@v):+.4f} S plus/minus {S(ab[0]):.3f}% {S(ab[1]):.3f}% D={contrast(ab):+.3f} pp')
    return (zero,plus,minus),pre

A,A_PRE=a_analysis()
stamp('A done')

# B. Save verbatim generated texts as compressed JSON lines, not any tensors.
def b_analysis():
    log('\nB: free writing; distinct adjacent bigrams within each 80 samples (no starter)')
    tabs=[('stock',E),('plus',P),('minus',M),('half+',E+.125*role),('half-',E-.125*role)]
    byarm=[]
    with gzip.open('poems.jsonl.gz','wt',encoding='utf-8') as f:
        for name,tab in tabs:
            txt=STOCK if name=='stock' else write(tab,N)
            a=counts(txt)
            byarm.append(a)
            dd=[]
            for i,row in enumerate(txt.tolist()):
                t=row[1:]
                dd.append([len(set(t)),len(set(zip(t,t[1:])))/(LEN-1)])
                f.write(json.dumps([name,BSEED+i,m.decode(row)],ensure_ascii=False)+'\n')
            dd=torch.tensor(dd,dtype=F).mean(0)
            log(f'B {name}: distinct chars={dd[0]:.4f} distinct bigram fraction={dd[1]:.4f} no-pair poems={int((a.sum(1)==0).sum())} {describe(a)}')
    pre=ab_summary('B',byarm[0],byarm[1:3],910702)
    log(f'B half dose D={contrast(byarm[3:]):+.3f} pp')
    return byarm[:3],pre

B,B_PRE=b_analysis()
stamp('B done')

# C: only the final subject position changes, never an earlier instance of the same ID.
background=torch.cat((STOCK[:NC,:25],torch.full((NC,1),TILDE,dtype=torch.long)),dim=1)
base=background.size(1)
Cbuf=Cache(NC,base+3)
for t in range(base): Cbuf.step(E[background[:,t]],background,t,'none')

def ccase(subject,offset,suffix='愛',check=False):
    suf=[subject]+m.encode(suffix)
    assert STAR not in suf
    ids=torch.cat([background,torch.tensor(suf).expand(NC,-1)],1)
    for j,token in enumerate(suf):
        emb=E[token].expand(NC,-1)
        if not j: emb=emb+offset
        ret=Cbuf.step(emb,ids,base+j,'both' if j==len(suf)-1 else 'none')
    if check:
        raw=E[ids]; raw[:,base]+=offset
        full=read(ids,embedded=raw,floor=True)
        err=max(float((a-b[:,-1]).abs().max()) for a,b in zip(ret,full))
        gate(err<1e-10,f'C suffix cache {voc[subject]}{suffix} vs full positional intervention err={err:.3g}')
    return torch.stack([a[:,[I,Y]] for a in ret],1)   # [poem, pointer on/off, 我/你]

def difference(x):
    return x[...,1]-x[...,0]

def ceffect(st,swap):
    a,b=map(difference,st)
    a1,b1=map(difference,swap)
    return torch.stack((a-b,a-a1,b1-b,(a-a1+b1-b)/2),-1)

def swap_c(d,suffix='愛',check=False):
    return [ccase(I,-d,suffix,check),ccase(Y,d,suffix,check)]

def c_analysis():
    log('\nC: constructed matched pairs; first 24 samples then ~ and subject then suffix, IDs unchanged in patches.')
    log('Rows: real 我, real 你, 我 with 你 coordinate, 你 with 我 coordinate. Y=P(你)-P(我). G=Y(real 我)−Y(real 你), T=mean of signed patch shifts.')
    for suffix in ('愛','也愛','疼'):
        st=swap_c(torch.zeros_like(v),suffix,True)
        sw=swap_c(role,suffix,True)
        c=ceffect(st,sw)
        for p,name in enumerate(['on','off']):
            for name2,r in zip(['我','你','我→你','你→我'],st+sw):
                h=r[:,p,:].mean(0)
                log(f'C {suffix} pointer {name} subject={name2} P我={h[0]:.5f} P你={h[1]:.5f} Y={difference(h):+.5f}')
            G,di,dy,T=c[:,p].mean(0)
            log(f'C {suffix} pointer {name} G={G:+.5f} from我={di:+.5f} from你={dy:+.5f} T={T:+.5f} T/G={T/G:.4f}')
        if suffix=='愛':
            stockc=st; mainc=c[:,0]
            idx=torch.randint(NC,(BOOT,NC),generator=rng(910703))
            samples=mainc[idx].mean(1)
            frac=samples[:,3]/samples[:,0]
            x=mainc.mean(0)
            pre=bool(x[0]>=.20 and x[3]/x[0]>=.5 and q(frac,.025)>0)
            log('C 愛 pointer on 95% paired CI G',ci(samples[:,0]),'T',ci(samples[:,3]),'T/G',ci(frac))
            for c1 in mainc.chunk(2):
                xx=c1.mean(0)
                log(f'C half G={xx[0]:+.5f} T={xx[3]:+.5f} fraction={xx[3]/xx[0]:.4f}')
    for name,d in [('tags 2/3',tag),('input.word',word),('orthogonal remainder',DIFF-role),('whole embedding',DIFF),('PC1 same norm',g*reg)]:
        sw=swap_c(d)
        c=ceffect(stockc,sw)
        log(f'C {name}, norm={d.norm():.5f}, patch Y(我→你)={difference(sw[0][:,0]).mean():+.5f} Y(你→我)={difference(sw[1][:,0]).mean():+.5f}')
        for j,flag in enumerate(['on','off']):
            G,di,dy,T=c[:,j].mean(0)
            log(f'C 愛 {name} pointer {flag} from我={di:+.5f} from你={dy:+.5f} T={T:+.5f} T/G={T/G:.4f}')
    # Natural contexts in the same fixed set; each patch isolated to the immediately preceding subject.
    for subject,shift,sign in [(I,-role,1),(Y,role,-1)]:
        b,t=torch.where((AIDS[:,:-1]==subject)&(AIDS[:,1:]==AI))
        if not len(b):
            log('C natural',voc[subject], 'no cases')
            continue
        vals=[]
        for bi,ti in zip(b.split(32),t.split(32)):
            seq=AIDS[bi]
            ii=torch.arange(len(bi))
            orig=read(seq)[ii,ti+1][:,[I,Y]]
            xe=E[seq]; xe[ii,ti]+=shift
            patched=read(seq,embedded=xe)[ii,ti+1][:,[I,Y]]
            vals.append(torch.stack([difference(orig),difference(patched)],1))
        seqs=torch.cat(vals)
        log(f'C natural {voc[subject]}愛 n={len(b)} poems={b.unique().numel()} Y before={seqs[:,0].mean():+.5f} after={seqs[:,1].mean():+.5f} signed transfer={sign*(seqs[:,0]-seqs[:,1]).mean():+.5f} expected-direction fraction={((sign*(seqs[:,0]-seqs[:,1]))>0).double().mean():.4f}')
    return stockc,mainc,pre

C0,C,C_PRE=c_analysis()
with open('per_seed.tsv','w',encoding='utf-8') as f:
    out=csv.writer(f,delimiter='\t',lineterminator='\n')
    out.writerow(['seed']+[stage+'_'+label+'_'+ch for stage in 'AB' for label in ['stock','plus','minus'] for ch in '我你']+['G','from_I','from_you','T'])
    for j in range(N):
        out.writerow([BSEED+j]+[float(h[j,k]) if j<len(h) else '' for stage in [A,B] for h in stage for k in (0,1)]+(C[j].tolist() if j<NC else ['']*4))

stamp('C done; controls start')
log('\nControls. A and B: pp, C: probability difference, all signed plus minus minus or T. Same observations as target, matched length; competition is two-sided.')
target = torch.tensor([contrast([h[:R] for h in stage[1:]]) for stage in [A,B]]+[float(C[:,3].mean())],dtype=F)
log('PC2 target A B C:',*(f'{k:+.6f}' for k in target))
bybank={'gauss':[],'standin':[]}
with open('controls.tsv','w',encoding='utf-8',buffering=1) as f:
    out=csv.writer(f,delimiter='\t',lineterminator='\n')
    out.writerow(['bank','index','standins','cos_pc2','A','B','C']+[stage+'_'+label+'_'+ch for stage in 'AB' for label in ['plus','minus'] for ch in '我你'])
    for family,k,vec,symbols in CONTROLS:
        tables=[E+sgn*.25*g*vec for sgn in (1,-1)]
        a=[afirst(tab) for tab in tables]
        b=[counts(write(tab,R)) for tab in tables]
        c=float(ceffect(C0,swap_c(g*vec))[:,0,3].mean())
        effect=[contrast(a),contrast(b),c]
        out.writerow([family,k,symbols,float(vec@v)]+effect+[float(s) for pair in [a,b] for mat in pair for s in mat.sum(0)])
        bybank[family].append(effect)
        log(f'{family} {k:02d} {symbols} cos(v)={float(vec@v):+.4f} A={effect[0]:+.5f} B={effect[1]:+.5f} C={effect[2]:+.5f}')
        if (k+1)%10==0 or k+1==PER: stamp(f'{family} {k+1}/{PER}')

clear = torch.ones(3,dtype=torch.bool)
log('\nAbsolute-effect comparisons by family; tail=(1+ties or better)/(1+39).')
for name,bank in bybank.items():
    x=torch.tensor(bank,dtype=F).abs()
    gate(bool(x.isfinite().all()) and len(x)==PER,name+' complete, finite')
    for j,lab in enumerate('ABC'):
        h=x[:,j]; ge=int((h>=target[j].abs()).sum()); tail=(1+ge)/(1+len(h))
        log(f'{lab} {name} target={target[j]:+.5f}, null |effect| median={q(h,.5):.5f} p95={q(h,.95):.5f} max={float(h.max()):.5f}, ≥target={ge}/{PER} tail={tail:.3f}')
        clear[j] &= tail<=.05

da=contrast(A[1:]); db=contrast(B[1:])
pa=bool(A_PRE and clear[0] and da*target[0]>0)
pb=bool(B_PRE and clear[1] and db*target[1]>0)
pc=bool(C_PRE and clear[2])
verdict='SUPPORTED' if pa and pb and da*db>0 else 'PARTIAL' if pa or pb else 'REFUTED'
log('Registered bars A/B: |D|≥5 pp, stock between, retention≥0.50, interval excludes zero, same sign at 96, both tails ≤0.05. C: G≥0.20, T/G≥0.50, lower CI>0, both tails ≤0.05.')
log('Non-control bars A/B/C:',A_PRE,B_PRE,C_PRE,'both null banks cleared:',clear.tolist())
gate(sha('PREREG.md')==LOCK, 'PREREG.md unchanged '+LOCK)
end=sha(FILE)
gate(end==ORIGINAL==SHA,'end weights sha256 unchanged '+end)
gate(torch.equal(E,(W['input.word']+W['input.meaning']@W['descriptors']).T) and torch.equal(U,(W['output.word']+W['output.meaning']@W['descriptors']).T),'stock embedding and readout intact')
log(f'VERDICT {verdict} A={pa} D={da:+.3f} pp B={pb} D={db:+.3f} pp, opposite-sign bet A={da<0} B={db<0}. Separate C={pc} T/G={C[:,3].mean()/C[:,0].mean():.4f}.')
stamp(f'D91 done peak RSS={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024:.1f} MiB')
OUT.close()
