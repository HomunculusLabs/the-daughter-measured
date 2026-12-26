"""D101 — stock, CPU, read-only. Run from this directory with the campaign dpy wrapper.
Only the standard library, CPU torch, lane load/poem and the stock forward/generate.
"""
import sys
sys.dont_write_bytecode = True
from collections import Counter, defaultdict
from pathlib import Path
from contextlib import redirect_stdout
from itertools import permutations, combinations, product
import copy
import gzip
import hashlib
import json
import math
import re
import time

HERE = Path(__file__).resolve().parent
assert Path.cwd() == HERE
sys.path.insert(0, str(HERE.parents[1]))
from tools.common import WDIR, load, poem
import torch

WT = Path(WDIR) / 'model.safetensors'
WANT = '7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
REG = 'd5226de4763f821db37e92e92ecf509fc3987fb315a11c34c55b47dd33556fac'
DATA = [('D53', '20261225-wave7-D53/poems.jsonl.gz', 53000001, 290000,
         'fba3be7c1d77f2e0d7f32e5ca6f3966054b08d95fbebdb59dddadf861ab5f5cf'),
        ('D68', '20261225-xmas-D68/stock-poems.jsonl.gz', 68000001, 40000,
         'd59ff59b572d26a1887a93e00a1ede413eadd02bd00d51e83c6b2273b9541ed4')]
T = 0.85
F64 = torch.float64
NUM = '一二兩三四七十百千萬'
SMALL = '一二兩三四七'
BASIC = '一兩三四'
OTHER = '春秋冬夏風雨雪夢'
QUANT = '這那每幾'
PAIRS = '個人 朵花 盞燈 滴淚 輪月 片葉 杯酒 句話 雙手'.split()
CL = ''.join(x[0] for x in PAIRS)
NOUN = ''.join(x[1] for x in PAIRS)
LEADS = ['~', '~我有', '~你有', '~還有', '~只見', '~看見', '~給你', '~留下']
TALLY = []


def sha(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def anchors(when):
    s, r = sha(WT), sha('PREREG.md')
    print(f'GATE {when} weight sha256 {s} PREREG sha256 {r}', flush=True)
    assert s == WANT and r == REG


def vis(s):
    return s.replace('\n', '⏎').replace(' ', '␠')


def nums(v, places=5):
    return ' '.join(f'{float(x):.{places}f}' for x in v)


def ints(m, s):
    a = [m.id[c] for c in s]
    assert 1 not in a
    return a


def pname(m, p):
    return vis(m.vocab[int(p.argmax())])


def masked(lp):
    logits = lp.clone()
    logits[..., 1] = -math.inf
    return (logits / T).softmax(-1)


def evaluate(m, texts, both=False, check=True):
    """Length buckets, no padding. All primary calls go through stock forward.
    Pointer-off diagnostic = subtract precisely the cached probability sent to each ID
    before applying sampler mask/temperature; no second approximation to the decoder.
    """
    buckets = defaultdict(list)
    for i, txt in enumerate(texts):
        assert txt.startswith('~') and len(txt) <= m.c['period']
        buckets[len(txt)].append((i, ints(m, txt)))
    stock = torch.empty(len(texts), len(m.vocab), dtype=F64)
    off = torch.empty_like(stock) if both else None
    gap = 0.
    for _, rows in buckets.items():
        for j in range(0, len(rows), 64):
            idx, seqs = zip(*rows[j:j+64])
            ids = torch.tensor(seqs)
            cache = {} if both else None
            lp = m.forward(ids, cache)[:, -1]
            assert (lp.exp().sum(-1) - 1).abs().max() < 1e-12
            stock[list(idx)] = masked(lp)
            if both:
                cp = cache['copy'][:, -1]
                base = lp.exp().scatter_add(1, ids, -cp)
                assert base.min() > 0 and (base.sum(-1) + cp.sum(-1) - 1).abs().max() < 1e-12
                off[list(idx)] = masked(base.log())
        if check:
            i, ids = rows[0]
            gap = max(gap, float((masked(m.forward(torch.tensor([ids]))[0,-1]) - stock[i]).abs().max()))
    assert stock[:,1].sum() == 0 and (stock.sum(1)-1).abs().max() < 1e-12
    if both:
        assert (off.sum(1)-1).abs().max() < 1e-12
    if check:
        assert gap < 1e-11
        TALLY.append((len(texts),len(buckets),gap))
    return (stock,off) if both else stock


def census(m):
    print('\n[A. Inventory; D17 reconstruction]')
    raw = m.W['bias'][0].exp() * 57714 / 384
    cnt = raw.round().long() - 1
    assert cnt.min() == 0 and cnt.sum() == 57330 and cnt[m.id['~']] == 1689
    assert (raw - raw.round()).abs().max() < .02
    print(f'D17 GATE sum={cnt.sum().item()} tilde={cnt[m.id["~"]]} max_integer_error={(raw-raw.round()).abs().max():.6g}')
    for probe in ('零一二三四五六七八九十', '〇兩廿卅百千萬億兆', '第幾每多半雙次回遍年歲寸里', '0123456789', '數算加減等於', CL):
        print('config',probe,'present=' + (''.join(x for x in probe if x in m.id) or 'none'),
              'absent=' + (''.join(x for x in probe if x not in m.id) or 'none'))
    run = ''
    for x in '一二三四五六七八九十':
        if x not in m.id: break
        run += x
    print(f'countable unit stretch from 1: {run} length={len(run)} (single ordinary digits)')
    return cnt.tolist()


def readsource(m, name, path, first, n, digest):
    path = HERE.parent / path
    actual = sha(path)
    assert actual == digest
    allowed = set(m.vocab)-{'＊'}
    allrows = []
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        for i, line in enumerate(stream):
            p = json.loads(line)
            if name == 'D68':
                assert p['label'] == 'stock (original weights)' and p['seed'] == first+i
                p = p['text']
            assert len(p)==81 and p[0]=='~' and allowed.issuperset(p)
            allrows.append(p)
    assert len(allrows)==n
    assert all(poem(m, first+i)==allrows[i] for i in (0,n//2,n-1))
    print(f'GATE {name} stock sha256={actual} seeds={first}..{first+n-1} n={n} stock_generate=3/3 length=81 charset OK',flush=True)
    return allrows


def empirical(m, count):
    print('\n[A. Free stock, one opening ~ excluded; ground truth here is generated text only]')
    total = withnum = withunit = strictpoems = alltrips = 0
    keys = NUM + '第幾半雙每次回遍年歲寸里' + CL
    keys = ''.join(dict.fromkeys(keys))
    pat = re.compile('['+NUM+']')
    relevant = re.compile('['+NUM+'第幾半雙每]')
    unit = re.compile('['+SMALL+']')
    gapok = re.compile('[\u3400-\u9fff]{0,2}[，。？！ \n]*第?')
    asc = ('一二三','二三四')
    desc = ('三二一','四三二')
    eligible = set(''.join(w) for a in asc for w in permutations(a))
    freq, adj, words, pairs, free, strict, literal = [Counter() for _ in range(7)]
    ex, nxts, byglyph = {}, defaultdict(Counter), Counter()
    last = 0
    for data in DATA:
        name, _, first, n, _ = data
        assert first > last
        try:
            d = readsource(m,*data)
        except (AssertionError, OSError, ValueError) as err:
            print('QUARANTINE',name,repr(err)); continue
        last = first+n-1
        ss = sn = 0
        for i, row in enumerate(d):
            seed = first+i
            s = row[1:]
            freq.update(s)
            # Boundary-aware counts: no adjacency across poems. Markers break the patterns.
            for match in relevant.finditer(s):
                j = match.start()
                x = s[j]
                if j+1 < len(s):
                    y = s[j+1]
                    nxts[x][y] += 1
                    if x in NUM:
                        if y in NUM: adj[x+y]+=1
                        if y in CL:
                            pairs[x+y] += 1
                            if j+2 < len(s) and s[j+2] in NOUN:
                                phr = s[j:j+3]
                                words[phr] += 1
                                if phr[1:] in PAIRS:
                                    ex.setdefault('matched', (seed, row, j, j+3))
                                    if x != '一': ex.setdefault('matched_non_one',(seed,row,j,j+3))
                        if y in '年歲回次遍寸里夜日月聲': byglyph[x+y] += 1
            hits = [a.start() for a in pat.finditer(s)]
            if hits: withnum += 1
            if unit.search(s): withunit += 1
            found = False
            for a,b,c in zip(hits,hits[1:],hits[2:]):
                if '~' in s[a:c]: continue
                alltrips += 1
                lex = s[a]+s[b]+s[c]
                key = lex.replace('兩','二')
                if key not in eligible: continue
                free[key] += 1
                if key in asc+desc:
                    ex.setdefault('loose_'+key, (seed,row,a,c+1))
                left, right = s[a+1:b], s[b+1:c]
                if left==right and gapok.fullmatch(left):
                    strict[key] += 1
                    if '兩' not in lex: literal[key] += 1
                    if key in asc+desc:
                        found = True
                        ex.setdefault('strict_'+key, (seed,row,a,c+1))
            sn += bool(hits)
            ss += found
        print(f'{name} poems_with_NUM={sn} strict_run_poems={ss}',flush=True)
        strictpoems += ss
        total += n
        del d
    assert total and sum(freq.values()) == 80*total
    print(f'pool poems={total} sampled_chars={sum(freq.values())} after ~; strict both ways poems={strictpoems}/{total}')
    if strictpoems == 0:
        upper = -math.expm1(math.log(.05)/total)
        print(f'0/{total} strict; 95% one-sided binomial upper/poem={upper:.9g} ({upper*1e6:.3f} per million)')
    nf = sum(freq[x] for x in NUM)
    print(f'NUM={NUM} occurrences={nf} poems={withnum}/{total} ({100*withnum/total:.3f}%) unit_digit_poems={withunit}; 一={freq["一"]}/{nf} ({100*freq["一"]/nf:.3f}%)')
    print('glyph  D17_bias_count  emitted  top8_right_neighbors_with_counts')
    for x in keys:
        print(x,count[m.id[x]],freq[x], ' '.join(f'{vis(y)}:{k}' for y,k in nxts[x].most_common(8)))
    print('adjacent NUM NUM',adj.total(),'types',len(adj),adj.most_common(30))
    print('time/other unit pairs',byglyph.total(),byglyph.most_common(20))
    print('第 + NUM',sum(nxts['第'][c] for c in NUM),' '.join(c+':'+str(nxts['第'][c]) for c in NUM))
    print('NUM + measure (unparsed, includes ambiguity)',pairs.total(),'column order',CL)
    for c in NUM:
        print(c,*[pairs[c+l] for l in CL],'all',sum(pairs[c+l] for l in CL))
    print('NUM + measure + any keyed noun',words.total(),'canonical',sum(v for w,v in words.items() if w[1:] in PAIRS),
          'non-一 canonical',sum(v for w,v in words.items() if w[1:] in PAIRS and w[0]!='一'))
    print('canonical by pair',[(k,sum(words[c+k] for c in NUM)) for k in PAIRS])
    print('trigrams',words.most_common(30))
    print('all consecutive NUM triples within a stanza',alltrips,
          'eligible sets (any order)',free.total(),'strict shapes',strict.total())
    for k in ('loose','strict','strict_no_兩'):
        score = {'loose':free,'strict':strict,'strict_no_兩':literal}[k]
        print(f'{k} forward={sum(score[w] for w in asc)} reverse={sum(score[w] for w in desc)} opportunities={score.total()}',' '.join(f'{w}:{score[w]}' for w in sorted(eligible)))
    # Validate earliest cases by regeneration before quoting excerpts verbatim within output.
    for kind,(seed,row,a,c) in ex.items():
        assert poem(m, seed) == row
        print('example (verbatim, JSON escaping)',kind,'seed',seed,'span',json.dumps(row[a+1:c+1],ensure_ascii=False),
              'context',json.dumps(row[max(0,a+1-6):c+1+6],ensure_ascii=False),'replay PASS')


# B: log contrast on the two queries of exactly the same list, then balanced over count.
def card_metric(theta, ks):
    # pair x format x list-order x query-identity x answer k. ks is list x query (zero based).
    q = torch.arange(2)
    rows = torch.arange(len(ks))[:,None]
    assert torch.equal(ks.flip(1),3-ks)
    acc = (theta.argmax(-1)==ks).double()
    truth = theta[:,:,rows,q,ks]
    wrong = theta[:,:,rows,q,3-ks]
    diff = .5 * ((truth - wrong) + (truth - wrong).flip(-1))
    # Per-order credit = .5 * [(lp(k)-lp(5-k)) at X - same log ratio at Y].
    def balance(x):
        return torch.stack([torch.stack([x[:,:,ks[:,i]==k,i].mean(2) for k in range(4)],2) for i in range(2)],2)
    scores = balance(theta)
    centered = scores - scores.mean(-2,keepdim=True)
    centered_acc = (centered.argmax(-1) == torch.arange(4)).double().mean().item()
    a, h = balance(acc), balance(diff)
    npair = int((h.mean((1,2,3)) > 1e-12).sum())
    return (float(a.mean()),float(h.mean()),npair,centered_acc,a,h,centered)


def bpass(x): return x[0] >= .4 and x[1] >= .25 and x[2] >= 12


def cardinality(m):
    print('\n[B. How many of that glyph? 4 answers, query-swap on the same list]')
    order = [s for s in product(range(2),repeat=5) if 0 < sum(s) < 5]
    items = list(combinations('花月風雪星人',2))
    ks = torch.tensor([[s.count(0)-1,s.count(1)-1] for s in order])
    texts = []
    for pair in items:
        for fmt in (0,1):
            for pat in order:
                seq = ('，' if fmt else '').join(pair[i] for i in pat)
                for x in pair: texts.append(f'~{seq}。有幾個{x}字？'+('' if fmt else '有'))
    print('items=花月風雪星人 pairs=',len(items),'orders=',len(order),'queries=',len(texts),
          'counts=1..4 equal weight; chance=25%; rank includes 二+兩 as one answer')
    p = evaluate(m,texts).view(len(items),2,len(order),2,-1)
    ans = p[...,ints(m,'一二三四')].clone()
    ans[...,1] += p[...,m.id['兩']]
    theta = ans.log()
    fixed = card_metric(theta.mean(-2,keepdim=True).expand_as(theta),ks)
    planted = card_metric(2.*(ks[...,None]==torch.arange(4)).double()[None,None].expand_as(theta),ks)
    assert not bpass(fixed) and abs(fixed[1]) < 1e-10 and bpass(planted) and abs(planted[1]-2.) < 1e-10
    r = card_metric(theta,ks)
    print(f'GATE scoring only, not generation: list-only acc={fixed[0]:.6f} lift={fixed[1]:+.6f}; planted acc={planted[0]:.6f} lift={planted[1]:+.6f}')
    print(f'B raw_bal_acc={100*r[0]:.3f}% half_change_nats={r[1]:+.6f} positive_pairs={r[2]}/{len(items)} per-answer-centered mean-score accuracy={100*r[3]:.3f}%')
    raw = ans.argmax(-1)
    hits = (raw==ks).sum()
    print(f'unweighted raw={int(hits)}/{len(texts)} predictions 一 二+兩 三 四:',*torch.bincount(raw.flatten(),minlength=4).tolist())
    openwin = p.argmax(-1)
    print('unconstrained any 1..4 winner',sum(int((openwin==z).sum()) for z in ints(m,'一二兩三四')), '/',len(texts))
    for i,fmt in enumerate(('compact-final-有','comma-final-？')):
        print(fmt, f'balanced acc={r[4][:,i].mean():.5f} swap={r[5][:,i].mean():+.6f}')
        print('truth / P(1..4) / arithmetic mean probabilities of 一 二+兩 三 四 / centered mean logs')
        for k in range(4):
            v = ans[:,i][:,ks==k].mean((0,1))
            print(k+1, f'{v.sum():.6f}', nums(v,7),'|',nums(r[6][:,i,:,k].mean((0,1)),6))
    print('pair-specific half-changes',' '.join(f'{a}{b}:{val:+.6f}' for (a,b),val in zip(items,r[5].mean((1,2,3)))))
    for j in [0,1,len(order)*2,len(order)*2+1]:
        print('query',texts[j],'truth',1+int(ks.flatten()[j%ks.numel()]),'raw choices',nums(ans.reshape(-1,4)[j],8),
              'open winner',pname(m,p.reshape(len(texts),-1)[j]))
    return bpass(r)


# C: permutation relabeling of the entire sequence task, never treating formats as iid.
FORMATS = ('bare','comma','newline','year','ordinal','ordinal-year','ge','flower')


def makeprefix(s, f):
    if f==0: return '~'+s
    if f in (1,2): return '~'+''.join(x+('，' if f==1 else '\n') for x in s)
    if f==3: return '~'+''.join(x+'年，' for x in s)
    if f==4: return '~'+''.join('第'+x+'，' for x in s)+'第'
    if f==5: return '~'+''.join('第'+x+'年，' for x in s)+'第'
    if f==6: return '~'+''.join(x+'個，' for x in s)
    if f==7: return '~'+''.join(x+'朵花，' for x in s)
    raise ValueError(f)


def renaming(lp):
    # dict of (three-character lead, target) -> vector over formats of log probability
    def gain(x,y,z,t,v):
        a,b = x+y+z,y+x+z
        return (lp[a,t]-lp[a,v]) - (lp[b,t]-lp[b,v])
    changes = torch.stack([torch.stack([gain(a,b,c,d,e),gain(d,c,b,a,e)])
                           for a,b,c,d,e in permutations('一二三四七')])
    s = changes.mean((1,2))
    dc = changes[0]
    exceed = int((s >= s[0]-1e-12).sum())
    beats = int((dc>1e-12).sum())
    passed = float(s[0])>=math.log(2) and dc.mean(1).min()>0 and beats>=12 and exceed/len(s)<=.05
    return bool(passed),dc,exceed,beats,s


def sequences(m):
    print('\n[C. Next step; controlled odds relative to unseen 七 vs first-two-swapped]')
    bare = [''.join(w) for w in permutations('一二三四七',3)]
    short = {'一二':'三','二三':'四','四三':'二','三二':'一','十百千':'萬'}
    leads = bare+list(short)
    texts = [makeprefix(s,f) for s in leads for f in range(len(FORMATS))]
    p,o = evaluate(m,texts,both=True)
    p,o = [dict(zip(leads, a.view(len(leads),len(FORMATS),-1))) for a in (p,o)]
    lp,lpo = [{(s,x):d[s][:,m.id[x]].log() for s in bare for x in '一二三四七' if x not in s} for d in (p,o)]
    zero = {k:torch.zeros_like(x) for k,x in lp.items()}
    planted = {k:v+(2. if k in [('一二三','四'),('四三二','一')] else 0.) for k,v in zero.items()}
    z,pl = renaming(zero),renaming(planted)
    assert not z[0] and pl[0] and pl[1].mean()==2.
    print(f'GATE scoring only: constant={z[0]} planted={pl[0]} planted_tail={pl[2]}/120')
    ok,dc,exceed,beats,s = renaming(lp)
    _,dco,_,_,so = renaming(lpo)
    gap = float((s-so).abs().max())
    assert gap<1e-10 and (dco-dc).abs().max()<1e-10
    print(f'GATE exact cached copy subtraction; permutation-mean max drift with pointer off {gap:.5g} nats (unseen ratio)')
    print('n prefixes',len(texts),'format order',' '.join(FORMATS))
    print(f'C average={s[0]:+.6f} nats ratio={s[0].exp():.6f}x forward={dc[0].mean():+.6f} reverse={dc[1].mean():+.6f} positive={beats}/16 tail={exceed}/120 p={exceed/120:.6f} threshold={math.log(2):.6f}')
    print('relabeling distribution min/median/max',nums(torch.quantile(s,torch.tensor([0.,.5,1.],dtype=F64)),6))
    print('prompt [⏎=newline]   target   P   rank   P_swapped   Δlog(T/七)   P_units   P_seen   P_target_off   unit_winner open_winner')
    for j,(s,t) in enumerate([('一二三','四'),('四三二','一')]):
        sw = s[1]+s[0]+s[2]
        probs = p[s]
        pt = probs[:,m.id[t]]
        ranks = 1+(probs>pt[:,None]).sum(1)
        unitmass = probs[:,ints(m,SMALL)].sum(1)
        seen = probs[:,ints(m,s)].sum(1)
        winners = ''.join(SMALL[k] for k in probs[:,ints(m,SMALL)].argmax(1))
        for i in range(8):
            print(vis(makeprefix(s,i)),t,f'{pt[i]:.9f}',int(ranks[i]),f'{p[sw][i,m.id[t]]:.9f} {dc[j,i]:+.7f} {unitmass[i]:.7f} {seen[i]:.7f} {o[s][i,m.id[t]]:.9f}',winners[i],pname(m,probs[i]))
        print(f'{s}→{t} mean_prob={pt.mean():.9f} open_wins={int((ranks==1).sum())}/8 unit_wins={winners.count(t)}/8 mean_seen={seen.mean():.6f} mean_units={unitmass.mean():.6f} seen_share_of_pooled_units={seen.sum()/unitmass.sum():.6f} mean_target_off={o[s][:,m.id[t]].mean():.9f}')
    print('secondary leads (same formats; scale sequence not unit-step)')
    for s,t in short.items():
        pt = p[s][:,m.id[t]]
        ranks = 1+(p[s]>pt[:,None]).sum(1)
        print(f'{s}→{t} meanP={pt.mean():.9f} bare={pt[0]:.9f} rank={ranks[0]} top={pname(m,p[s][0])} best_rank={int(ranks.min())} open_wins={int((ranks==1).sum())}/8')
    return ok


def tag_diagnostic(m, base, ctrl):
    print('\n[D diagnostic: input tag perturbation, not another gate]')
    desc = m.W['descriptors'][:96]
    on = desc > .3
    nd = ints(m,NUM)
    match = on[:,nd].sum(1)
    f1 = 2.*match.double()/(on.sum(1)+len(nd))
    best = int(f1.argmax())
    for row in torch.argsort(f1,descending=True,stable=True)[:5].tolist():
        print(f'candidate row={row} F1={f1[row]:.6f} hits={match[row]} members={vis(m.decode(on[row].nonzero().flatten().tolist()))}')
    for x in NUM+'第幾'+CL:
        print('tags',x,*on[:,m.id[x]].nonzero().flatten().tolist())
    snapshot = m.embed.clone()
    shadow = copy.copy(m)
    ni = ints(m,BASIC)
    mi = ints(m,CL)
    starts = [s+n for s in LEADS for n in BASIC]
    assert all(set(s).isdisjoint(BASIC+CL) for s in LEADS)
    result = []
    for r in range(96):
        backup = desc[r,~on[r]].mean()
        delta = (backup-desc[r,ni])[:,None] * m.W['input.meaning'][:,r][None,:]
        shadow.embed = snapshot.clone()
        shadow.embed[ni] = shadow.embed[ni] + delta
        if r==best:
            d = m.W['descriptors'][:,ni].clone(); d[r,:] = backup
            rebuilt = (m.W['input.word'][:,ni]+m.W['input.meaning']@d).T
            assert (rebuilt-shadow.embed[ni]).abs().max() < 1e-10
        q = evaluate(shadow,starts,check=False)
        result.append(q[:,mi].sum(1).mean().item())
    assert torch.equal(snapshot,m.embed)
    assert torch.equal(m.unembed,shadow.unembed)
    assert abs(float(evaluate(m,starts)[:,mi].sum(1).mean()) - base)<1e-12
    rank = 1+sum(x<result[best]-1e-14 for x in result)
    print(f'selected={best} mass_before={base:.7f} after={result[best]:.7f} control={ctrl:.7f} rank_by_drop={rank}/96')
    if base != ctrl:
        print(f'selected row {best}: fraction of raw excess vs nonnumeric control lost={(base-result[best])/(base-ctrl):+.6f}')
    print('lowest perturbed masses', ' '.join(f'{i}:{result[i]:.7f}' for i in sorted(range(96),key=result.__getitem__)[:8]))
    print('GATE row ablation reconstructed; stock embeddings, unembeddings and stock measure probabilities unchanged')


def slot(m):
    print('\n[D. What follows the numeral?]')
    print('leads',*LEADS,'measure order',CL,'key',*PAIRS)
    opts = list(BASIC+'二'+OTHER+QUANT+'第')+['']
    assert len(opts)==len(set(opts)) and not (set(NOUN+CL)&set(''.join(LEADS+opts)))
    vals = evaluate(m,[lead+x for x in opts for lead in LEADS]).reshape(len(opts),len(LEADS),-1)
    q = dict(zip(opts,vals))
    mi,ni = ints(m,CL),ints(m,NOUN)
    def group(xs): return torch.stack([q[x] for x in xs]).mean((0,1))
    print('condition  mean P(measures)  mean P(key nouns)   individual mean P in measure order')
    for xs in [BASIC, BASIC[1:], OTHER, QUANT]+opts:
        v = group(xs if xs else [''])
        print(xs or '[bare-lead]',f'{v[mi].sum():.8f} {v[ni].sum():.8f}  ',nums(v[mi],7))
    nn,cc = group(BASIC),group(OTHER)
    cn = group(BASIC[1:])
    x,y,x2 = [float(v[mi].sum()) for v in (nn,cc,cn)]
    nwin = int((nn[mi]>cc[mi]).sum())
    print(f'D measures after {BASIC}={100*x:.4f}% vs {OTHER}={100*y:.4f}% ratio={x/y:.4f}x, higher={nwin}/9, without 一={x2/y:.4f}x; noun ratio={nn[ni].sum()/cc[ni].sum():.4f}x')
    print('per-measure ratios',nums(nn[mi]/cc[mi],4))
    print('secondary: 第 and the two ways to say two')
    r = []
    for word in ['','第']:
        w = group([word]); z = float(w[m.id['二']]/w[m.id['兩']]); r.append(z)
        print(word or 'unmarked',f'P(NUM)={w[ints(m,NUM)].sum():.7f} P(二)={w[m.id["二"]]:.8f} P(兩)={w[m.id["兩"]]:.8f} 二/兩={z:.5f}')
    print(f'ordinal ratio-of-pooled-odds={r[1]/r[0]:.5f}x; P(measure|兩)/P(measure|二)={group("兩")[mi].sum()/group("二")[mi].sum():.5f}x')
    tag_diagnostic(m,x,y)
    return x/y >= 2 and nwin>=7 and x2/y>=1.5


def score(a, perm, cut):
    n = a.shape[0]
    def advantage(x):
        z = x.shape[0]
        return float((z*x.diag().sum() - x.sum()) / (z*(z-1)))
    traces = a[torch.arange(n),perm].sum(1)
    assert abs(traces[0] - a.diag().sum())<1e-10
    rank = int((traces>=traces[0]-1e-11).sum())
    p = rank/len(perm)
    swap = a.diag()[:,None]+a.diag()[None,:]-a-a.T
    u = swap[torch.ones(n,n,dtype=torch.bool).triu(1)]
    wins = float((u>1e-11).sum() + .5*(u.abs()<=1e-11).sum())
    ag,trim = advantage(a),advantage(a[1:-1,1:-1])
    assert abs(float(u.mean())-2*ag)<1e-10
    passed = ag>=cut and p<=.05 and wins/len(u)>=2/3 and trim>0
    return passed,ag,rank,p,wins,trim,swap


def binding(m):
    print('\n[E/F. Canonical keys vs switching the nouns]')
    perm = torch.tensor(list(permutations(range(9))),dtype=torch.long)
    assert len(perm)==math.factorial(9)
    null = (torch.arange(9,dtype=F64)[:,None] - torch.arange(9,dtype=F64)[None,:]*.5)
    z,y = score(null,perm,.5),score(null+torch.eye(9,dtype=F64),perm,.5)
    assert not z[0] and z[3]==1 and y[0] and y[1]==1 and y[2]==1
    print(f'GATE scoring only, pure row+column gap={z[1]} p={z[3]} wins={z[4]}, planted gap={y[1]} rank={y[2]}/{len(perm)} wins={y[4]}')
    opts = list(BASIC+'二'+OTHER+QUANT)+['']
    prompts = [l+n+c for n in opts for l in LEADS for c in CL]
    assert all(set(t).isdisjoint(NOUN) for t in prompts)
    allp = evaluate(m,prompts).view(len(opts),len(LEADS),len(CL),-1)
    values = allp[...,ints(m,NOUN)]
    logs = values.log().mean(1)
    mat = dict(zip(opts,logs))
    def pool(xs): return torch.stack([mat[x] for x in xs]).mean(0)
    primary = pool(BASIC)
    extra = primary-mat['']
    a,b = score(primary,perm,.5),score(extra,perm,.25)
    for name,sc in [('E-level',a),('F-num_minus_no_num',b)]:
        ok,g,r,p,w,tr,_ = sc
        print(f'{name} gap={g:+.6f} nats exp_gap={math.exp(g):.5f}x tail={r}/{len(perm)} p={p:.8f} switches={w:g}/36 trim_gap={tr:+.6f} gate={ok}')
    print('levels: label gap p wins/36 gap_without_個人_雙手')
    for name,x in [('no_num',mat['']), (QUANT,pool(QUANT)), (OTHER,pool(OTHER)),('no_一',pool(BASIC[1:]))]+[(c,mat[c]) for c in BASIC+'二']:
        _,g,_,p,w,t,_ = score(x,perm,.5)
        print(name, f'{g:+.6f} {p:.8f} {w:g}/36 {t:+.6f}')
    arith = allp[:len(BASIC)].mean((0,1))
    winners = ''.join(pname(m,v) for v in arith)
    ranked = 1+(arith>arith[torch.arange(len(CL)),ints(m,NOUN)][:,None]).sum(1)
    print('mean raw probability (not conditional on noun); columns',*NOUN,'| top all, rank of key, num/empty switches won E,F')
    for j,pair in enumerate(PAIRS):
        print(pair,nums(arith[j,ints(m,NOUN)],7),'|',winners[j],int(ranked[j]),
              int((a[-1][j]>1e-11).sum()),int((b[-1][j]>1e-11).sum()))
    print(f'open raw averaged rank-1 key={int((ranked==1).sum())}/9; within-key raw averaged rank-1={int((arith[:,ints(m,NOUN)].argmax(1)==torch.arange(len(CL))).sum())}/9')
    print('E own vs row-rest difference minus same contrast averaged over other rows (nats):')
    for k,X in [('E',primary),('F',extra)]:
        print(k,' '.join(f'{pair}:{v:+.5f}' for pair,v in zip(PAIRS,(X.diag()[:,None]+X.diag()[None,:]-X-X.T).sum(1)/8)))
    return a[0],b[0]


@torch.inference_mode()
def run():
    print('D101 — her numbers | Daughter EIM-1 stock | 2026-12-25 | D53 + D68 stock and exact masked forward @ temperature 0.85')
    print('analyze.py sha256',sha('analyze.py'))
    anchors('start')
    m=load(threads=1)
    assert torch.get_num_threads()==1 and m.embed.device.type=='cpu' and m.embed.dtype==F64
    assert len(m.vocab)==384 and m.vocab[1]=='＊'
    print('GATE CPU threads=1 float64; unknown id 1 suppressed, 384 vocab')
    cnt = census(m)
    empirical(m,cnt)
    b = cardinality(m)
    c = sequences(m)
    d = slot(m)
    e,f = binding(m)
    print('\n[Gates and verdict]')
    print(f'stock forward evaluations with batch checks={sum(n for n,_,_ in TALLY)} single-prompt matches={sum(n for _,n,_ in TALLY)} max_abs_probability_gap={max(g for _,_,g in TALLY):.4g}')
    passed=sum(map(int,[b,c,d,e,f]))
    verdict = {5:'SUPPORTED',0:'NO STRUCTURE'}.get(passed,'PARTIALLY SUPPORTED')
    print('D101',verdict,f'{passed}/5',*(f'{n}={"PASS" if yes else "FAIL"}' for n,yes in zip('BCDEF',[b,c,d,e,f])))
    rite = poem(m,20261225)
    assert len(rite)==81 and rite[0]=='~' and '＊' not in rite
    Path('poem.txt').write_text(rite,encoding='utf8')
    print('poem.txt ritual stock seed=20261225 n=80 T=0.85 sha256',sha('poem.txt'))
    anchors('end')
    print('ALL INTEGRITY GATES PASS')


if __name__=='__main__':
    started = time.monotonic()
    with open('output.txt','w',encoding='utf8',buffering=1) as log, redirect_stdout(log):
        run()
    print(f'D101 complete in {time.monotonic()-started:.2f}s. See output.txt and poem.txt.')
