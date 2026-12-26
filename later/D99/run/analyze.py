"""D99: paired Mandarin placement and context contrasts. Run: .../dpy analyze.py

No fitting, hidden prompts or text selection. All strengths are log probabilities
(nats) from Daughter.forward unless explicitly labelled control or arithmetic.
"""
from __future__ import annotations
import sys
sys.dont_write_bytecode = True
import copy
import csv
import hashlib
import itertools
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, median

HERE = Path(__file__).resolve().parent
assert Path.cwd() == HERE, 'Run from the D99 run directory'
sys.path.insert(0, str(HERE.parents[1] / 'tools'))
import torch
from common import load, poem, WDIR

PIN = '7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
PRE = 'e6f8faa3479dc566fde65c1d60ff3a0a6d02da729fa91293a456d8d24c1c4970'
WEIGHT = Path(WDIR) / 'model.safetensors'
EPS = 1e-9
ROWS = ('VO', 'BA', 'LE', 'MA', 'DE', 'NUM')
DOMAINS = {'order': ('VO', 'BA'), 'particle': ('LE', 'MA', 'DE'), 'measure': ('NUM',)}
CROSSES = ('ORDER-2', 'PARTICLE-Q', 'MEASURE-GAP', 'MEASURE-NEAR')
ARMS = ('full', 'last1', 'last2', 'vocab', 'unigram')
ORDER = '寄信 買花 留酒 帶水 念詩 寫字 唱曲 點燈'.split()
END = ['', '', '', '', '聽', '看', '聽', '看']
VERBS = '聽歌 寫詩 看花 念字 開門 買酒 穿衣 點燈'.split()
POSSESS = '手很冷 心很暖 燈很亮 花開了 信來了 衣很舊 詩很美 夢很長'.split()
UNITS = '朵花 杯酒 盞燈 滴水 雙手 句詩 片葉 頁紙'.split()
CLASS = '朵紅花/杯紅酒 輪明月/盞明燈 滴清淚/輪清月 雙小手/朵小花 片白雲/杯白酒 句好話/杯好酒 片秋葉/輪秋月 盞新燈/句新詩'.split()
FLIPS = list(itertools.product((-1, 1), repeat=8))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def grade(d):
    return 1.0 if d > EPS else 0.0 if d < -EPS else 0.5


def count_str(ds):
    c = Counter(map(grade, ds))
    return f'{c[1]}/{len(ds)} wins {c[0.5]} ties {c[0]} losses'


def accuracy(ds):
    return mean(map(grade, ds))


def pct(a):
    return f'{100*a:.2f}%'


def sign_flip(x):
    """Exhaustive one-sided random block-label reference on the mean."""
    assert len(x) == 8
    ref = mean(x)
    return sum(mean(i*j for i,j in zip(x,s)) >= ref - EPS for s in FLIPS) / len(FLIPS)


def a_bar(block_acc):
    return mean(block_acc) >= .75 and sum(a > .5 for a in block_acc) >= 7


def b_bar(block_delta):
    return (sum(d > EPS for d in block_delta) >= 7 and median(block_delta) >= .10
            and sign_flip(block_delta) <= .05/3)


def a_null(block_acc):
    return sum(a_bar([a if z>0 else 1-a for a,z in zip(block_acc,s)]) for s in FLIPS) / len(FLIPS)


def b_null(block_delta):
    # The gate includes sign_flip: precompute its reference values once.
    null = [mean(d*s for d,s in zip(block_delta,ss)) for ss in FLIPS]
    total = 0
    for z,m in zip(FLIPS,null):
        d = [x*s for x,s in zip(block_delta,z)]
        if sum(x>EPS for x in d)>=7 and median(d)>=.10 and sum(y>=m-EPS for y in null)/len(null)<=.05/3:
            total += 1
    return total / len(FLIPS)


@dataclass(frozen=True)
class Swap:
    row: str
    block: str
    variant: str
    g: str
    f: str
    start: int   # index of the first transposed char in the string including ~


@dataclass(frozen=True)
class Cross:
    row: str
    block: str
    variant: str
    g1: str      # for each string, score only the last char conditional on the rest
    f1: str
    g2: str
    f2: str


def design():
    a, b = [], []
    def add(row, block, variant, left, xy, right):
        assert len(xy)==2 and xy[0]!=xy[1]
        p = Swap(row,block,variant,left+xy+right,left+xy[::-1]+right,len(left))
        a.append(p)
        return p
    for vo,t in zip(ORDER,END):
        for s,r in zip('我你她他','你我你我'):
            right = '給'+r+t+'。'
            v = add('VO',vo,s+r,'~'+s+'會',vo,right)
            z = add('BA',vo,s+r,'~'+s+'把',vo[::-1],right)
            k = v.start+2
            b.append(Cross('ORDER-2',vo,s+r,v.g[:k],v.f[:k],z.g[:k],z.f[:k]))
    for vo in VERBS:
        v,o = vo
        for s in '我你她他':
            add('LE',vo,s,'~'+s,v+'了',o+'。')
            add('MA',vo,s,'~'+s+v,o+'嗎','？')
        for s in '你妳她他':
            p,q = '~誰在'+vo, '~'+s+'在'+vo
            b.append(Cross('PARTICLE-Q',vo,s,p+'呢',p+'嗎',q+'嗎',q+'呢'))
    for pred in POSSESS:
        for s in '我你她他':
            add('DE',pred,s,'~'+s,'的'+pred[0],pred[1:]+'。')
    for mn in UNITS:
        for num in '一兩三四':
            add('NUM',mn,num,'~還有',num+mn[0],mn[1]+'。')
    for label in CLASS:
        (m1,mod,n1),(m2,other,n2) = label.split('/')
        assert mod==other and n1!=n2 and m1!=m2
        for p in ('~一','~還有一','~這一','~那一'):
            for name,bridge in (('MEASURE-GAP',mod),('MEASURE-NEAR','')):
                x,y = p+m1+bridge, p+m2+bridge
                b.append(Cross(name,label,p,x+n1,x+n2,y+n2,y+n1))
    a.sort(key=lambda z: ROWS.index(z.row))
    b.sort(key=lambda z: CROSSES.index(z.row))
    return a,b


def validate(m,a,b):
    assert len(m.vocab)==384 and m.vocab[1]=='＊' and m.vocab[0]=='~'
    for bn,order in ((a,ROWS),(b,CROSSES)):
        assert Counter(z.row for z in bn)=={k:32 for k in order}
        assert len(set((z.row,z.block,z.variant) for z in bn))==len(bn)
        assert all(t==4 for t in Counter((z.row,z.block) for z in bn).values())
    aa = [s for z in a for s in (z.g,z.f)]
    bb = [s for z in b for s in (z.g1,z.f1,z.g2,z.f2)]
    assert len(set(aa))==len(aa)
    for p in a:
        assert Counter(p.g)==Counter(p.f)
        assert [i for i,(x,y) in enumerate(zip(p.g,p.f)) if x!=y]==[p.start,p.start+1]
        assert p.g[-1]==p.f[-1] and p.g[-1] in '。？'
    for q in b:
        assert q.g1[-1]==q.f2[-1] and q.g2[-1]==q.f1[-1] and q.g1[-1]!=q.g2[-1]
        assert Counter(q.g1+q.g2)==Counter(q.f1+q.f2)
        assert len({len(s) for s in (q.g1,q.f1,q.g2,q.f2)})==1
        if q.row!='ORDER-2':
            assert q.g1[:-1]==q.f1[:-1] and q.g2[:-1]==q.f2[:-1]
        k = {'ORDER-2':1,'MEASURE-GAP':1,'PARTICLE-Q':3,'MEASURE-NEAR':0}[q.row]
        if k:
            assert q.g1[-k-1:]==q.f2[-k-1:] and q.f1[-k-1:]==q.g2[-k-1:]
    tokens = set(''.join(aa+bb))
    assert tokens.issubset(m.vocab) and '＊' not in tokens
    for s in set(aa+bb):
        assert s[0]=='~' and len(s)==len(set(s)) and len(s)<m.c['period']
        assert 1 not in m.encode(s) and m.decode(m.encode(s))==s
    print(f'DESIGN placement={len(a)} pairs ({len(aa)} distinct arms); crossed={len(b)} quartets ({len(set(bb))} distinct target strings across {len(bb)} arms; shared arms allowed)')
    print(f'CHECK vocab={len(m.vocab)} layers={m.c["layers"]} used={len(tokens)} out_of_vocab=0 id1=0 repeated_target=0 duplicated_placement_arm=0 longest_string={max(map(len,aa+bb))} (includes ~)')
    print('CHECK exact adjacent swaps and balanced quartets, literal encode/decode PASS; alphabet_used='+''.join(sorted(tokens)))


def short(c,k):
    return '~'+c[1:][-k:]


class Reader:
    """Teacher forcing, retaining only final positions. Resets use the SAME lookup."""
    def __init__(self,m,a,b):
        self.id = m.id
        cs = {s[:i] for z in a for s in (z.g,z.f) for i in range(1,len(s))}
        cs |= {s[:-1] for z in b for s in (z.g1,z.f1,z.g2,z.f2)}
        cs |= {short(c,k) for c in cs for k in (1,2,3)}
        # Bias-only is a real stationary unigram; use one row by construction.
        self.unigram = m.W['bias'][0].log_softmax(-1).tolist()
        self.full = {}
        self.vocab = {}
        self.norm_shift = {}
        group = defaultdict(list)
        for c in sorted(cs):
            group[len(c)].append(c)
        no = copy.copy(m)  # only the scoring function differs, never the tensors
        def suppress(x,name,index):
            score = m._scores(x,name,index)
            return torch.full_like(score,-torch.inf) if name=='pointer' else score
        no._scores = suppress
        norm, mix, single = 0.,0.,0.
        seen = 0
        for n in sorted(group):
            ctx = group[n]
            for off in range(0,len(ctx),96):
                batch = ctx[off:off+96]
                ids = torch.tensor([m.encode(c) for c in batch],dtype=torch.long)
                cache = {}
                lp = m.forward(ids,cache)[:,-1,:]
                lv = no.forward(ids)[:,-1,:]
                assert torch.isfinite(lp).all() and torch.isfinite(lv).all()
                probs,vocab = lp.exp(),lv.exp()
                cp = cache['copy'][:,-1,:]
                budget = cp.sum(-1,keepdim=True)
                assert (budget<1).all()
                recon = ((1-budget)*vocab).scatter_add(1,ids,cp)
                mix = max(mix,(probs-recon).abs().max().item())
                for v in (probs,vocab):
                    norm = max(norm,(v.sum(-1)-1).abs().max().item())
                for i,c in enumerate(batch):
                    self.full[c]=lp[i].tolist()
                    self.vocab[c]=lv[i].tolist()
                    self.norm_shift[c]=math.log1p(-budget[i,0].item())
                    # Independent 1-prefix calls to the unmodified forward (no cache).
                    alone = m.forward(torch.tensor([m.encode(c)]))[0,-1]
                    single = max(single,(alone-lp[i]).abs().max().item())
                    seen += 1
        assert seen==len(cs) and norm<1e-12 and mix<1e-12 and single<1e-10
        print(f'CHECK stock.forward vs single identical within tolerance: {seen}/{len(cs)} contexts x {len(m.vocab)} logprobs max_error={single:.3e}; norm max_error={norm:.3e}; suppressed vocabulary + cache copy reconstructs stock max_prob_error={mix:.3e} PASS')

    def last(self,s,arm):
        c,j = s[:-1],self.id[s[-1]]
        if arm=='full':
            assert s[-1] not in c
            d = self.full[c][j] - self.vocab[c][j]
            assert abs(d-self.norm_shift[c])<1e-10
            return self.full[c][j]
        if arm=='vocab': return self.vocab[c][j]
        if arm=='unigram': return self.unigram[j]
        assert arm in ('last1','last2','last3')
        return self.full[short(c,int(arm[-1]))][j]

    def path(self,s,arm):
        return [self.last(s[:i+1],arm) for i in range(1,len(s))]


def delta4(scores):
    g,f,h,j = scores
    return (g-f)+(h-j)


def controls():
    print('\nCHANCE / sensitivity (arithmetic, NOT model results)')
    print('Chance=50.00% per oriented comparison; half credit for ties at |delta|<=1e-9. Exact label yardstick: 256 flips of 8 whole blocks; variants never flipped separately.')
    print(f'Placement bar: 75.00% and >=7/8 majority blocks. Hard bar: >=7/8 positive blocks, median >=0.10 nats, flip <=0.05/3 = {.05/3:.6f}.')
    for prob in (.5,.7,.8,.9):
        tail = sum(math.comb(8,k)*prob**k*(1-prob)**(8-k) for k in (7,8))
        print(f'IDEALIZED independent block reliability={prob:.1f} P(>=7/8)={tail:.6f} ({pct(tail)}); upper bound on joint power under this sign model')
    for d,label in ((1,'aligned'),(-1,'opposite'),(0,'constant')):
        # Unit test a known positive (+0.5 per arm), its reverse and equality.
        scores = [.5*d,0,.5*d,0]
        diff = delta4(scores)
        assert diff==d
        aa = [accuracy([diff]*4)]*8
        bb = [mean([diff]*4)]*8
        assert a_bar(aa)==b_bar(bb)==(d>0)
        print(f'CALIBRATION {label} scoring rule: delta={d:+d} placement={pct(mean(aa))} passA={a_bar(aa)} passB={b_bar(bb)} hard_flip={sign_flip(bb):.6f}')
    print('No p-values for populations: common templates, related lexical choices, deterministic checkpoint.')


def save(name,rows):
    with open(name,'w',encoding='utf-8',newline='') as f:
        wr = csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t',lineterminator='\n')
        wr.writeheader()
        wr.writerows(rows)
    print(f'ARTIFACT {name} rows={len(rows)} sha256={sha(name)}')


def placement(r,a):
    out=[]
    for z in a:
        row = dict(row=z.row,block=z.block,variant=z.variant,g=z.g,f=z.f,swap_index=z.start)
        for arm in ARMS:
            g,f = r.path(z.g,arm), r.path(z.f,arm)
            d = [x-y for x,y in zip(g,f)]
            i = z.start-1
            assert all(x==0 for x in d[:i])
            if arm=='full':
                row.update(g_lp=math.fsum(g),f_lp=math.fsum(f),first=d[i],second=d[i+1],tail=math.fsum(d[i+2:]),mark=d[-1],
                           through_swap=math.fsum(d[:i+2]),no_mark=math.fsum(d[:-1]))
                assert abs(row['g_lp']-row['f_lp']-math.fsum(d))<EPS
            row[arm]=math.fsum(d)
        assert abs(row['unigram'])<EPS
        out.append(row)
    return out


def crossed(r,b):
    out=[]
    for z in b:
        row = dict(row=z.row,block=z.block,variant=z.variant,g1=z.g1,f1=z.f1,g2=z.g2,f2=z.f2)
        for arm in ARMS+('last3',):
            vals = [r.last(s,arm) for s in (z.g1,z.f1,z.g2,z.f2)]
            if arm=='full':
                row.update(g1_lp=vals[0],f1_lp=vals[1],g2_lp=vals[2],f2_lp=vals[3],d1=vals[0]-vals[1],d2=vals[2]-vals[3])
            row[arm]=delta4(vals)
        assert abs(row['unigram'])<EPS
        if z.row!='MEASURE-NEAR': assert abs(row['last1'])<EPS
        if z.row=='PARTICLE-Q': assert max(abs(row[k]) for k in ('last2','last3'))<EPS
        if z.row!='ORDER-2': assert abs(row['full']-row['vocab'])<EPS
        out.append(row)
    return out


def grouped(rows,key):
    groups = defaultdict(list)
    for z in rows:
        groups[z[key]].append(z)
    return groups


def column(rows,key):
    return [z[key] for z in rows]


def blocks(rows,key,stat=mean):
    return [stat(column(g,key)) for g in grouped(rows,'block').values()]


def pattern(pairs):
    # Both directions correct, first only, second only, neither; any tie separate.
    cnt = Counter((grade(x),grade(y)) for x,y in pairs)
    out = [cnt[k] for k in ((1,1),(1,0),(0,1),(0,0))]
    ties = len(pairs)-sum(out)
    return 'both=%d/%d first_only=%d second_only=%d neither=%d ties=%d' % (out[0],len(pairs),*out[1:],ties)


def summarize_a(a,b):
    print('\nA | Complete adjacent reversals; + = preferred order. Deltas are nats per pair. Rates use half ties.')
    ar = grouped(a,'row')
    clears={}
    for name,rows in ar.items():
        d = column(rows,'full')
        acc = blocks(rows,'full',accuracy)
        means = blocks(rows,'full')
        clears[name]=a_bar(acc)
        print(f'A {name}: {count_str(d)} acc={pct(accuracy(d))} majority={sum(x>.5 for x in acc)}/8 mean={mean(d):+.4f} median={median(d):+.4f} pass={clears[name]} block_margin_flip={sign_flip(means):.6f} chance_of_A_bar={a_null(acc):.6f}')
        print('  accuracy: '+' '.join(f'{arm}={pct(accuracy(column(rows,arm)))}' for arm in ARMS+('no_mark','through_swap')))
        print('  wins: '+' '.join(f'{arm}={sum(x>EPS for x in column(rows,arm))}/32' for arm in ARMS[:-1]+('no_mark','through_swap')))
        local = column(rows,'last1')
        print(f'  vs last1: full_minus_last1={100*(accuracy(d)-accuracy(local)):+.2f}pp; '+pattern(list(zip(d,local))))
        print('  blocks wins/4:mean_nats '+' '.join(f'{k}={sum(x>EPS for x in column(g,"full"))}/4:{mean(column(g,"full")):+.4f}' for k,g in grouped(rows,'block').items()))
        z = rows[0]
        print(f'  first {z["g"]} vs {z["f"]} logP={z["g_lp"]:.4f} vs {z["f_lp"]:.4f} delta={z["full"]:+.4f} last1={z["last1"]:+.4f}')
    outcomes=[]
    for family,keys in DOMAINS.items():
        go = sum(clears[k] for k in keys)>=(2 if len(keys)>1 else 1)
        outcomes.append(go)
        print(f'A-DOMAIN {family} cleared={sum(clears[k] for k in keys)}/{len(keys)} gate={go} '+ ' '.join(f'{arm}={pct(mean(accuracy(column(ar[k],arm)) for k in keys))}' for arm in ARMS+('no_mark','through_swap')))
    for arm in ARMS+('no_mark','through_swap'):
        score = mean(mean(accuracy(column(ar[k],arm)) for k in keys) for keys in DOMAINS.values())
        print(f'A-MACRO {arm} equal_domains={pct(score)} pooled={pct(accuracy(column(a,arm)))} {count_str(column(a,arm))}')
    assert all(abs(v)<EPS for v in column(a,'unigram'))
    print('A-ORDER matched VO and BA preferences. first=VO second=BA')
    joints = [(x,y,z) for x,y,z in zip(ar['VO'],ar['BA'],grouped(b,'row')['ORDER-2'])]
    for x,y,z in joints:
        assert (x['block'],x['variant'])==(y['block'],y['variant'])==(z['block'],z['variant'])
        assert abs(x['second']+y['second']-z['full'])<EPS
    for arm in ('full','last1','last2','vocab','through_swap'):
        pairs = [(x[arm],y[arm]) for x,y,_ in joints]
        print(f'  {arm} {pattern(pairs)} joint-margin {count_str([x+y for x,y in pairs])}, mean={mean(x+y for x,y in pairs):+.4f}')
    print('  mean full quartet decomposition: '+' '.join(f'{k}={mean(x[k]+y[k] for x,y,_ in joints):+.4f}' for k in ('first','second','tail','full')))
    for x,y,_ in joints[::4]:
        print(f'  ORDER sample {x["g"]} vs {x["f"]} {x["full"]:+.4f} ; {y["g"]} vs {y["f"]} {y["full"]:+.4f}')
    return sum(outcomes),sum(clears.values())


def summarize_b(b):
    print('\nB | Paired log interactions, sum of two directed log margins. Blocks average 4 variants; ties only count half in accuracies. Strict both needs both > 0.')
    n=0
    br = grouped(b,'row')
    for name,rows in br.items():
        confirm = name!='MEASURE-NEAR'
        means = blocks(rows,'full')
        d = column(rows,'full')
        loo = [mean(means[:i]+means[i+1:]) for i in range(len(means))]
        ok = b_bar(means)
        n += int(confirm and ok)
        print(f'B {name} confirmatory={confirm}: blocks {count_str(means)} mean={mean(means):+.4f} median={median(means):+.4f} leave_one=[{min(loo):+.4f},{max(loo):+.4f}] flip={sign_flip(means):.6f} chance_of_B_bar={b_null(means):.6f} bar={ok}')
        print(f'  variants: {count_str(d)} acc={pct(accuracy(d))}; '+pattern([(z['d1'],z['d2']) for z in rows]))
        print('  mean and positive blocks: '+' '.join(f'{arm}={mean(column(rows,arm)):+.4f}({sum(x>EPS for x in blocks(rows,arm))}/8)' for arm in ARMS+('last3',)))
        print('  matched-null max_abs: '+' '.join(f'{arm}={max(map(abs,column(rows,arm))):.3e}' for arm in ('last1','last2','last3','unigram'))+f' full-vocab={max(abs(u["full"]-u["vocab"]) for u in rows):.3e}')
        print('  block means: '+' '.join(f'{label}={mean(column(g,"full")):+.4f}' for label,g in grouped(rows,'block').items()))
        for label,g in grouped(rows,'block').items():
            z=g[0]
            print(f'  {label} first {z["g1"]}/{z["f1"]} {z["d1"]:+.4f}; {z["g2"]}/{z["f2"]} {z["d2"]:+.4f}; interaction={z["full"]:+.4f}')
        if name.startswith('MEASURE'):
            listing = {k:mean(column(g,'full')) for k,g in grouped(rows,'block').items()}
            units = sorted({v[0] for label in CLASS for v in label.split('/')})
            print('  omit every block with one unit, remaining blocks: mean, positive/remaining, median')
            for unit in units:
                ds = [v for k,v in listing.items() if unit not in (k[0],k.split('/')[1][0])]
                print(f'  omit {unit} {mean(ds):+.4f} {sum(d>EPS for d in ds)}/{len(ds)} {median(ds):+.4f}')
    return n


def diagnostics(a,b):
    """Post hoc breakdowns of existing items only. See POSTHOC.md, 2026-12-25."""
    print('\nEXPLORATORY | after inspecting the first results, not new confirmatory tests; see POSTHOC.md')
    same = (sha('placement.tsv')=='9ce8adfbb1dd73cff797070d96c49078d0ba312e9ff5bef456118448a7373cd2'
            and sha('crossed.tsv')=='03ef2b17c282d3c7ddf3b4ef798b7222bccb3ab27c47f92ee5385006cd7811a9')
    print(f'CHECK both item tables byte-identical to pre-diagnostics run={same}; no changes to registered design or verdict')
    particle = [z for z in a if z['row'] in DOMAINS['particle']]
    print('A subtotals LE + MA + DE: '+' '.join(f'{arm}={sum(x>EPS for x in column(particle,arm))}/{len(particle)}' for arm in ('full','last1','last2','no_mark','through_swap')))
    for name in ('VO','BA'):
        print(f'A {name} first=through_swap second=full '+pattern([(z['through_swap'],z['full']) for z in a if z['row']==name]))
    # Signed log odds L(s) = log P(呢 | ~s在VO) - log P(嗎 | ~s在VO).
    q = [z for z in b if z['row']=='PARTICLE-Q']
    ds=defaultdict(list)
    print('B PARTICLE-Q: L = log(P(呢)/P(嗎)); w=誰 u=mean(你,妳) t=mean(她,他).')
    for v,rows in grouped(q,'block').items():
        assert len(set(column(rows,'d1')))==1
        w=rows[0]['d1']
        p={z['variant']:-z['d2'] for z in rows}
        u=mean([p['你'],p['妳']])
        t=mean([p['她'],p['他']])
        assert abs(w-(u+t)/2-mean(column(rows,'full')))<EPS
        for k,val in [('L(誰)',w), *((f'L({s})',x) for s,x in p.items()), *((f'誰-minus-{s}',w-x) for s,x in p.items()),
                      ('w-u',w-u),('w-t',w-t),('t-u',t-u)]:
            ds[k].append(val)
        print(f'  {v} w={w:+.4f} u={u:+.4f} t={t:+.4f} w-u={w-u:+.4f} w-t={w-t:+.4f} t-u={t-u:+.4f}')
    for k,d in ds.items():
        extra = f' flip={sign_flip(d):.6f} same_numerical_bar={b_bar(d)}' if k in ('w-u','w-t','t-u') else ''
        print(f'  {k} positive={sum(x>EPS for x in d)}/{len(d)} mean={mean(d):+.4f} median={median(d):+.4f}'+extra)
    print('  t-u is a no-wh control: both pronoun groups can ask polar questions. These cuts were chosen after inspection, not independent tests.')


@torch.inference_mode()
def main():
    pin0,pre0 = sha(WEIGHT),sha('PREREG.md')
    print('D99 | grammar | stock Daughter EIM-1 | 2026-12-25')
    print('START sha256 weights='+pin0+' PREREG.md='+pre0+' analyze.py='+sha(__file__))
    assert pin0==PIN and pre0==PRE
    m=load(threads=1)
    assert torch.get_num_threads()==1 and m.embed.device.type=='cpu' and m.embed.dtype==torch.float64
    print(f'CHECK CPU threads={torch.get_num_threads()} dtype={m.embed.dtype} torch={torch.__version__} raw temperature=1, no mask; no training')
    a,b=design()
    validate(m,a,b)
    controls()
    r = Reader(m,a,b)
    aa = placement(r,a)
    bb = crossed(r,b)
    save('placement.tsv',aa)
    save('crossed.tsv',bb)
    print('CHECK stationary unigram ties all swaps and interactions; fixed last1 ties all confirmatory interactions, last3 ties PARTICLE-Q; novel-target and pointer invariants PASS')
    da,ra = summarize_a(aa,bb)
    db = summarize_b(bb)
    print('\nVERDICT placement=%s domains=%d/3 rows=%d/6; beyond-adjacency=%d/3 confirmatory hard bars. No general competence inference.' % (('NOT SUPPORTED','PARTIAL','PARTIAL','SUPPORTED')[da],da,ra,db))
    diagnostics(aa,bb)
    raw = poem(m,20261225,n=80,temperature=.85,prompt='~')
    assert raw.startswith('~') and len(raw)==81
    Path('poem.txt').write_text(raw,encoding='utf-8')
    print('Ritual only, not data; unselected poem seed=20261225 n=80 temp=0.85 sha256='+sha('poem.txt'))
    pin1,pre1 = sha(WEIGHT),sha('PREREG.md')
    assert pin0==pin1==PIN and pre0==pre1==PRE
    print('END sha256 weights='+pin1+' PREREG.md='+pre1+' unchanged; all gates PASS')


if __name__=='__main__':
    with open('output.txt','w',encoding='utf-8',buffering=1) as fh:
        from contextlib import redirect_stdout
        with redirect_stdout(fh):
            main()
    print('D99 run complete; see output.txt, placement.tsv, crossed.tsv and poem.txt')
