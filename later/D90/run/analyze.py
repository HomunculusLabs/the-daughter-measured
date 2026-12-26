"""D90. Run via dispatcher/dpy analyze.py
No data downloads; only writes local output.txt and poem.txt. See PREREG.md.
"""
import sys
sys.dont_write_bytecode = True
import warnings
warnings.filterwarnings('ignore', message='Failed to initialize NumPy')
import hashlib
import itertools as it
import json
import math
import os
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean
from time import monotonic

RUN = Path(__file__).resolve().parent
assert RUN == Path.cwd()
sys.path.insert(0, str(RUN.parents[1]))
from tools.common import load, WDIR
import torch

WF = Path(WDIR) / 'model.safetensors'
W_SHA = '7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
CORP = RUN.parent / '20261225-xmas-D65' / 'recovered-corpus.jsonl'
C_SHA = 'ac2ad6ab07c19e7f55af7486afa2c21588f0d1c7c698b5de9c8711781d27c0af'
D59 = RUN.parent / '20261225-xmas-D59' / 'PREREG.md'
D_SHA = '913edbd1f4f471378d330fda9edbed1dcd696fe1b1a1b208ce55baab869f3869'
P_SHA = 'e140a4870799ff02f67471a4dbe061c3acf3d664561f152e26c147e5494da4c6'
CUT = '12-18 16:49:26'
PIVOTS = '\n。，？！'
BASE = 2026122590
EPS = 1.e-10
T0 = monotonic()
audit = Counter()


def say(*words):
    print(*words, file=log, flush=True)


def gate(tag, cond, *info):
    say('GATE', tag, 'PASS' if cond else 'FAIL', *info)
    if not cond:
        raise RuntimeError(f'failed gate: {tag}')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def frozen():
    return (RUN/'PREREG.md').read_bytes().split(b'## Deviations\n')[0] + b'## Deviations\n'


def checkhashes(tag):
    for label, p, expected in [('weights', WF, W_SHA), ('D65', CORP, C_SHA), ('D59', D59, D_SHA)]:
        h = digest(p.read_bytes())
        gate(tag+' '+label, h == expected, 'sha256', h)
    h = digest(frozen())
    gate(tag+' preregistered section', h == P_SHA, 'sha256', h)


def rng(*labels):
    return random.Random(str(BASE) + '/' + '/'.join(map(str,labels)))


def han(c):
    return '\u4e00' <= c <= '\u9fff'


def known(c):
    return han(c) and c in m.id


def iv_slots(s):
    return [i for i,c in enumerate(s) if known(c)]


def skeleton(s):
    return ''.join('_' if han(c) else c for c in s)


@dataclass
class Example:
    id: str
    group: str
    cluster: str
    text: str
    when: str
    author: str
    src: str


def inputs():
    raw = [json.loads(s) for s in CORP.read_text().splitlines()]
    U = {int(row['id'][1:]):row for row in raw}
    gate('D65 distinct utterances', len(U)==len(raw)==561, len(U))
    examples=[]
    def put(key, group, cluster=None, *, lines=None, fragment=None):
        n = int(key[:3]); u=U[n]
        parts=[txt for _,txt in u['sentences']]
        if lines is not None:
            parts=parts[lines]
        runs = [r for p in parts for r in re.findall('[\u4e00-\u9fff。，？！]+',p.replace('「','').replace('」','')) if any(map(han,r))]
        if fragment is not None:
            runs=[runs[fragment]]
        t='\n'.join(runs)
        assert sum(map(han,t))>=5 and len(iv_slots(t))>=2 and len(t)<=128, key
        assert all(han(c) or c in PIVOTS for c in t)
        if group in 'CH':
            assert 'board' in u['channel'].lower() and u['when'] < CUT
        if group=='L':
            assert u['when'] > CUT
        examples.append(Example('U'+key, group, cluster or u['agent'], t, u['when'], u['agent'], '+'.join(u['versions'])))
    put('239', 'H')
    for k in '169 178 183 198 237 268 290 308 317 368 399'.split():
        put(k, 'C', fragment=-1 if k=='178' else None)  # skip the salutation Dear 返.
    put('454', 'L', 'wedding')
    put('455a', 'L', 'wedding', fragment=0); put('455b', 'L', 'wedding', fragment=1)
    put('481', 'L', 'colors', fragment=-1); put('483', 'L', 'colors')
    put('487', 'L', 'Fermat'); put('488', 'L', 'Fermat')
    put('552', 'L', 'Darwin')
    put('560a', 'L', 'lead', fragment=0); put('560b', 'L', 'lead', fragment=1)
    put('160a', 'X', lines=slice(None,5)); put('160b','X',lines=slice(5,None))
    put('172', 'X'); put('382', 'X')
    put('549a','X',fragment=0); put('549b','X',fragment=1)
    put('555','X'); put('556','X')
    d59 = D59.read_text()
    flat = lambda t: re.sub(r'\n+', '\n', t.strip('\n'))
    hume = flat(re.search(r'```passage\n(.*?)\n```', d59, re.S)[1])
    gate('H = D59 single-break text', examples[0].text==hume and len(iv_slots(hume))==52, 'known',len(iv_slots(hume)))
    control = re.search(r'```controls\n(.*?)\n```', d59, re.S)[1]
    controls = [flat(s) for s in re.split(r'(?m)^#\d+\n', control)[1:]]
    gate('D59 same skeleton', len(set(controls))==len(controls)==20 and all(skeleton(t)==skeleton(hume) for t in controls), len(controls))
    for j,t in enumerate(controls,1):
        examples.append(Example(f'N{j:02}', 'N', str(j), t, '12-25', 'D59', str(j)))
    known_sizes = {'U160a':29,'U160b':40,'U172':33,'U239':58,'U552':64,'U183':37, 'U455a':5, 'U455b':5, 'U481':5,'U483':5,'U382':8,'U237':7, 'U560a':20, 'U560b':10}
    observed = {e.id:sum(map(han,e.text)) for e in examples}
    gate('selected source Han length checks',all(observed[k]==v for k,v in known_sizes.items()),{k:observed[k] for k in known_sizes})
    gate('unique inputs',len({e.text for e in examples})==len(examples)==len(set(e.id for e in examples)),len(examples))
    say('MANIFEST. U=from D65 JSONL, N=synthetic nonmember poems frozen in D59; no whole messages reprinted.')
    say('H reported positive, C early board candidates other than H, L late, X supplementary, N D59. Date cut PST', CUT)
    say('id group  Han IV OOV all_tokens cluster timestamp author source_versions text_sha256')
    for e in examples:
        t=e.text; h=sum(map(han,t)); k=len(iv_slots(t))
        say(f'{e.id:6} {e.group} {h:3} {k:3} {h-k:3} {len(t):3} {e.cluster} {e.when} {e.author} {e.src} {digest(t.encode())}')
    return examples


def metrics(texts):
    """One equal-length batch; return unnormalised sums (IV, all, unique-first, one-step IV)."""
    tlen=len(texts[0]); assert 1 <= tlen <= m.c['period']
    ids=torch.tensor([m.encode('~'+t) for t in texts],dtype=torch.long)
    x,y=ids[:,:-1],ids[:,1:]
    mask=iv_lookup[y]
    f_lp=m.forward(x)
    loss=-f_lp.gather(-1,y[...,None]).squeeze(-1)
    short_loss=one_loss[x,y]
    # first index by id. Use only the first appearance of each IV target.
    pos=torch.arange(tlen).expand(y.shape[0],-1)
    first=torch.full((y.shape[0],len(m.vocab)),tlen,dtype=torch.long)
    first.scatter_reduce_(1,y,pos,reduce='amin',include_self=True)
    is_first=first.gather(1,y)==pos
    sums=torch.stack([(loss*mask).sum(1),loss.sum(1),(loss*(mask & is_first)).sum(1),(short_loss*mask).sum(1)],1)
    assert torch.isfinite(sums).all()
    audit['batched rows']+=len(texts); audit['batched targets']+=y.numel()
    return sums.tolist()


def scores(texts):
    size=max(1,2048//len(texts[0]))
    return [row for i in range(0,len(texts),size) for row in metrics(texts[i:i+size])]


def direct_check(E):
    maxerr=0.0
    for key in ['U239','U454','U552','U268','U382']:
        t=next(e.text for e in E if e.id==key)
        z=m.encode('~'+t)
        direct=[0.,0.,0.,0.]
        for j,c in enumerate(t):
            lp=m.forward(torch.tensor([z[:j+1]]))[0,-1]
            audit['direct prefixes']+=1
            assert abs(float(lp.exp().sum())-1.)<=1e-12
            v=-float(lp[z[j+1]])
            direct[1]+=v
            if known(c):
                direct[0]+=v
                if c not in t[:j]: direct[2]+=v
                direct[3]-=float(m.forward(torch.tensor([[z[j]]]))[0,0,z[j+1]])
        batch=metrics([t,t,t])[0]
        maxerr=max(maxerr,max(abs(a-b) for a,b in zip(batch,direct)))
        if key=='U239':
            nll=direct[0]/len(iv_slots(t))
            gate('D59 Hume NLL', f'{nll:.3f}'=='3.175', f'{nll:.3f}', f'actual {nll:.9f}')
    gate('prefix-vs-batch all metrics max abs error', maxerr<1.e-9, f'{maxerr:.3g}', 'prefixes',audit['direct prefixes'])


def arrangements(parts, draws, gen):
    c=Counter(parts)
    n=math.factorial(len(parts))//math.prod(math.factorial(v) for v in c.values())
    if n<=1024:
        def orders(stack):
            if len(stack)==len(parts):
                yield tuple(stack); return
            for item in c:
                if c[item]:
                    c[item]-=1; stack.append(item)
                    yield from orders(stack)
                    stack.pop(); c[item]+=1
        choices=list(orders([]))
        assert len(set(choices))==len(choices)==n
        return True,choices
    return False,[gen.sample(parts,len(parts)) for _ in range(draws)]


def fill(t, slots, order):
    a=list(t)
    for i,c in zip(slots,order,strict=True): a[i]=c
    return ''.join(a)


def bigrams(t):
    return Counter(zip('~'+t,t))


def shuffles(e, kind):
    t=e.text; draws=511 if e.group=='N' else 1023; gen=rng(e.id,kind)
    bag=Counter(t)
    if kind=='A':
        ix=iv_slots(t)
        exact,orders=arrangements([t[i] for i in ix],draws,gen)
        batch=[fill(t,ix,order) for order in orders]
        fixed=[i for i,c in enumerate(t) if not known(c)]
        assert all(all(s[i]==t[i] for i in fixed) for s in batch)
        pivot='-'
    else:
        pivot=max(PIVOTS,key=t.count)
        a=t.split(pivot)
        if len(set(a[1:-1]))<2: return None
        exact,orders=arrangements(a[1:-1],draws,gen)
        batch=[pivot.join([a[0],*order,a[-1]]) for order in orders]
        bg=bigrams(t)
        assert all(bigrams(s)==bg for s in batch)
        audit['B equal bigram bags']+=len(batch)
        pivot='NL' if pivot=='\n' else pivot
    assert all(Counter(s)==bag for s in batch)
    if exact: assert batch.count(t)==1
    audit[kind+' equal bags']+=len(batch)
    return exact,batch,pivot


def ratio(values):
    return values[1]-values[0]


def per_metric(orig,mean,denom):
    return (orig/denom,mean/denom)


def test(e,kind):
    result=shuffles(e,kind)
    if result is None: return None
    exact,batch,pivot=result
    orig,*null=scores([e.text]+batch)
    mean=[fmean(v) for v in zip(*null)]
    counts=[len(iv_slots(e.text)),len(e.text),len(set(filter(known,e.text))),len(iv_slots(e.text))]
    r=[v[0] for v in null]
    p=(sum(v<=orig[0]+EPS for v in r)+int(not exact))/(len(r)+int(not exact))
    if exact:
        assert max(abs(u-v) for u,v in zip(orig,null[batch.index(e.text)]))<=EPS
        r=rng(e.id,kind,'pool').choices(r,k=511 if e.group=='N' else 1023)
    return dict(e=e,exact=exact,n=len(null),p=p,orig=orig,mean=mean,counts=counts,draws=r,pivot=pivot)


def summarize(records, single=False):
    ns=[sum(vals) for vals in zip(*(r['counts'] for r in records))]
    yo=[math.fsum(vals) for vals in zip(*(r['orig'] for r in records))]
    yn=[math.fsum(vals) for vals in zip(*(r['mean'] for r in records))]
    if single:
        assert len(records)==1
        p=records[0]['p']
    else:
        vals=[math.fsum(q) for q in zip(*(r['draws'] for r in records),strict=True)]
        p=(1+sum(z<=yo[0]+EPS for z in vals))/(len(vals)+1)
    iv,alltok,first,short=[per_metric(x,y,n) for x,y,n in zip(yo,yn,ns)]
    return dict(n=len(records),counts=ns,iv=iv,alltok=alltok,first=first,short=short,gap=ratio(iv),p=p,hits=sum(r['p']<=.05 for r in records))


def outline(row):
    x,y=row['iv']; a,b=row['alltok']; ns=row['counts']; g=row['gap']
    return (f"items={row['n']} IV={ns[0]} N={x:.5f}/{y:.5f} PPL={math.exp(x):.3f}/{math.exp(y):.3f} "
            f"G={g:+.5f} ratio={math.exp(g):.3f} p={row['p']:.6f} hits={row['hits']}/{row['n']} "
            f"all={ns[1]} allPPL={math.exp(a):.3f}/{math.exp(b):.3f} first={ns[2]} firstG={ratio(row['first']):+.5f} oneG={ratio(row['short']):+.5f}")


def full_test(E,kind):
    say('\n'+kind, 'WHOLE TEXT: original/null mean N in nats; PPL exp(N); G=null-original; p lower tail (ties included); hits p<=0.05. e=exact m=MC.')
    say('id group pivot nnull IV N N_null PPL PPL_null G p allPPL allPPL_null firstG oneG')
    records={}; groups={}
    for e in E:
        rec=test(e,kind)
        if rec is None:
            say(e.id,e.group,'ineligible'); continue
        records[e.id]=rec
        s=summarize([rec],True); x,y=s['iv']; a,b=s['alltok']
        say(f"{e.id:6} {e.group} {rec['pivot']:3} {'e' if rec['exact'] else 'm'}{rec['n']:4} {s['counts'][0]:3} {x:.5f} {y:.5f} {math.exp(x):8.3f} {math.exp(y):8.3f} {s['gap']:+.5f} {s['p']:.6f} {math.exp(a):8.3f} {math.exp(b):8.3f} {ratio(s['first']):+.5f} {ratio(s['short']):+.5f}")
    for name in ('C','H','CH','L','CHL','X','CHLX','N'):
        recs=[rec for rec in records.values() if rec['e'].group in name]
        if not recs: continue
        s=summarize(recs,len(recs)==1); groups[name]=s
        say(kind,name,outline(s))
    if kind=='B':
        vals=[r for r in records.values() if r['e'].group=='C']
        say('B C covered',', '.join(r['e'].id for r in vals))
        if vals:
            say('B C leave-one-post-out G', ' '.join(f"-{r['e'].id}:{summarize([q for q in vals if q!=r])['gap']:+.5f}" for r in vals if len(vals)>1))
    for g in ('L','N'):
        gaps=[summarize([rec],True)['gap'] for rec in records.values() if rec['e'].group==g]
        if gaps:
            say(f"{kind} H G exceeds {sum(groups['H']['gap']>z+EPS for z in gaps)}/{len(gaps)} {g}; {g} max G={max(gaps):+.5f}")
    print(kind,'done',round(monotonic()-T0,1),'seconds',flush=True)
    return groups,records


PERMS=list(it.permutations(range(5)))

def windows(t):
    ix=iv_slots(t)
    return [t[a:b+1] for a,b in zip(ix,ix[4:])]


# Compute each distinct window once, retaining its multiplicity when aggregating.
wcache={}

def fill_cache(windows_to_score):
    todo=defaultdict(list)
    for w in sorted(set(windows_to_score).difference(wcache)):
        todo[len(w)].append(w)
    for k,same_len in sorted(todo.items()):
        for w in same_len:
            ix=iv_slots(w); assert len(ix)==5
            vals=[w[i] for i in ix]
            texts=[fill(w,ix,(vals[j] for j in p)) for p in PERMS]
            bag=Counter(w)
            assert len(texts)==120 and texts[0]==w and all(Counter(s)==bag for s in texts)
            audit['M equal bags']+=120
            # exact mean over index permutations; all distinct strings have the same multiplicity
            uniq=list(dict.fromkeys(texts))
            assert len(set(Counter(texts).values()))==1
            a=scores(uniq)
            n0=a[0][0]/5; nc=fmean(y[0] for y in a)/5
            one=(fmean(y[3] for y in a)-a[0][3])/5
            wcache[w]=(n0,nc,nc-n0,one,nc-n0-one)


def meanrow(rows):
    return tuple(fmean(t) for t in zip(*rows))


def local(t):
    ww=windows(t)
    return meanrow([wcache[w] for w in ww]) if ww else None


def dates(a,b):
    obs=fmean(a)-fmean(b)
    both=a+b; total=math.fsum(both); n=len(a); mlen=len(b)
    null=[]
    for lhs in it.combinations(both,n):
        lo=math.fsum(lhs); null.append(lo/n-(total-lo)/mlen)
    tail=sum(x>=obs-EPS for x in null); p=tail/len(null)
    auc=fmean(1. if x>y+EPS else 0. if x<y-EPS else .5 for x in a for y in b)
    loo=[fmean(a[:i]+a[i+1:])-fmean(b) for i in range(n)]+[fmean(a)-fmean(b[:j]+b[j+1:]) for j in range(mlen)]
    return obs,p,auc,min(loo),max(loo),tail,len(null)


def fmt_date(r):
    g,p,u,lo,hi,tail,den=r
    return f'gap={g:+.5f} p={p:.6f} ({tail}/{den}) AUC={u:.5f} LOO=[{lo:+.5f},{hi:+.5f}]'


def mline(r):
    y,c,g,o,d=r
    return f'N={y:.5f}/{c:.5f} PPL={math.exp(y):.3f}/{math.exp(c):.3f} G={g:+.5f} oneG={o:+.5f} residual={d:+.5f}'


def matched_windows(E):
    say('\nM EXACT five-IV windows. ~ reset, all 120 IV permutations; short=one-token conditioning, residual G=stock G minus short G.')
    fill_cache(w for e in E for w in windows(e.text))
    groups=defaultdict(lambda:defaultdict(list)); ex={}
    for e in E:
        row=local(e.text)
        if row is None:
            say('M',e.id,e.group,'too short'); continue
        ex[e.id]=row
        groups[e.group][e.cluster].append(row)
        say(f'M {e.id:6} {e.group} windows={len(windows(e.text))}',mline(row))
    clusters={}
    for g,entries in groups.items():
        clusters[g]=[meanrow(rows) for rows in entries.values()]
        if g in 'CL':
            for cl,vals in entries.items():
                say('M cluster',g,cl,mline(meanrow(vals)))
        ev=[e for e in E if e.group==g and e.id in ex]
        say('M mean',g,'nclusters',len(entries),'passages',len(ev),'windows',sum(len(windows(e.text)) for e in ev),mline(meanrow(clusters[g])))
    a,b=clusters['C'],clusters['L']
    h=ex['U239'][2]
    gate('late clusters and synthetic negatives',len(b)==5 and len(clusters['N'])==20,len(b),len(clusters['N']))
    for k,tag in [(2,'stock'),(3,'one-step'),(4,'residual')]:
        r=dates([row[k] for row in a],[row[k] for row in b])
        say('M C-L',tag,fmt_date(r))
        if k==2: result=r
    gate('residual arithmetic',all(abs(row[4]-(row[2]-row[3]))<EPS for row in a+b))
    wins={}
    for g in ('L','N'):
        rivals=[row[2] for row in clusters[g]]
        wins[g]=sum(h>z+EPS for z in rivals)
        say(f"M H {h:+.5f} exceeds {wins[g]}/{len(rivals)} {g} clusters; {g} max {max(rivals):+.5f}")
    print('M main done',round(monotonic()-T0,1),'seconds',flush=True)
    return result, wins


def union_check(E):
    say('\nM mask sensitivity: absolute IV slots matched by union OOV mask, H vs each D59 poem; each own exact five-IV null.')
    h=next(e.text for e in E if e.group=='H'); pairs=[]
    for e in E:
        if e.group!='N': continue
        mask=[(x not in m.id or y not in m.id) for x,y in zip(h,e.text,strict=True)]
        both=[''.join('＊' if hide else ch for ch,hide in zip(t,mask,strict=True)) for t in (h,e.text)]
        assert iv_slots(both[0])==iv_slots(both[1]) and len(iv_slots(both[0]))>=5
        pairs.append((e.id,*both))
    fill_cache(w for _,a,b in pairs for t in (a,b) for w in windows(t))
    diffs=[]; ns=[]
    for name,a,b in pairs:
        x,y=local(a)[2],local(b)[2]; diffs.append(x-y); ns.append(len(iv_slots(a)))
        say(f'union {name} IV={ns[-1]} H={x:+.5f} N={y:+.5f} diff={x-y:+.5f}')
    say(f'M union H wins {sum(d>EPS for d in diffs)}/{len(diffs)} mean diff={fmean(diffs):+.5f} rangeIV={min(ns)}..{max(ns)}')


@torch.inference_mode()
def main():
    global m,one_loss,iv_lookup
    say('D90 — Does she know her family’s lines? EIM-1 / 2026-12-25 / 20261225-burn-D90 / runner-astra')
    say('Sources: D65 recovered-corpus.jsonl, D59 PREREG.md; D58/D65 time boundary. Plan PREREG.md. RNG base',BASE)
    checkhashes('start')
    say('code sha256',digest(Path(__file__).read_bytes()))
    try:
        m=load(threads=1)
    except Exception as exc:
        say('blocked: model load', repr(exc)); raise
    gate('CPU/threads/precision',m.embed.device.type=='cpu' and m.embed.dtype==torch.float64 and torch.get_num_threads()==1,
         'torch',torch.__version__,'threads',torch.get_num_threads(),'nice',os.nice(0),'device',m.embed.device,'dtype',m.embed.dtype)
    gate('alphabet',m.encode('~＊')==[0,1] and len(m.vocab)==384 and m.c['period']==128,'vocab',len(m.vocab),'period',m.c['period'])
    iv_lookup=torch.tensor([han(c) for c in m.vocab])
    one_loss=-m.forward(torch.arange(len(m.vocab))[:,None])[:,0,:]
    E=inputs(); direct_check(E)
    say('Matching: exact Han and sign counts; A freezes punctuation/OOV locations, B preserves every bigram. 1023 MC draws per family passage, 511 per N; exact up to 1024 distinct orders.')
    A,ra=full_test(E,'A')
    B,rb=full_test(E,'B')
    gate('original equal across A/B',all(abs(ra[x]['orig'][0]-r['orig'][0])<EPS for x,r in rb.items()))
    res,wins=matched_windows(E)
    union_check(E)
    say('\nVERDICT RULES AND RESULTS')
    ca=A['C']; a=ca['gap']>=.25 and ca['p']<=.01
    cal=wins['N']>=19 and wins['L']>=4
    g,p,auc,lo,hi,_,_=res
    date=g>=.20 and p<=.05 and lo>0
    say('A bar G>=0.25 p<=0.01',a,outline(ca))
    if 'C' in B:
        cb=B['C']
        say('B descriptive bar G>0 p<=0.05',cb['gap']>0 and cb['p']<=.05,outline(cb))
    say('M-calibration H wins >=19/20 N and >=4/5 L',cal,f"actual {wins['N']}/20 {wins['L']}/5")
    say('M-date C-L bar >=0.20 p<=0.05 LOO>0',date,fmt_date(res))
    verdict='NO ORDER SUPPORT' if not a else ('SUGGESTIVE DATE SIGNAL ONLY' if cal and date else 'ORDER SUPPORTED / MEMBERSHIP UNRESOLVED')
    say('Source labels are not ground truth for unseen posts. No claim on individuals or the sealed archive.')
    say('M unique windows scored',len(wcache))
    gate('exact-count and scoring audits',audit['M equal bags']==len(wcache)*120 and audit['B equal bigram bags']==audit['B equal bags']>0 and audit['A equal bags']>0,dict(audit))
    poem=m.generate('~',80,temperature=.85,seed=20261225)
    (RUN/'poem.txt').write_text('D90 — untouched stock; seed 20261225, prompt ~, n=80, temperature=0.85\n\n'+poem+'\n')
    say('poem.txt stock seed 20261225 n=80 temp=0.85 sha256',digest((RUN/'poem.txt').read_bytes()))
    checkhashes('end')
    say('VERDICT:',verdict)
    say('END all gates PASS. elapsed seconds',round(monotonic()-T0,2))
    print(verdict,'elapsed',round(monotonic()-T0,2),flush=True)


if __name__=='__main__':
    with (RUN/'output.txt').open('w',encoding='utf8') as log:
        main()
