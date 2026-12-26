"""D15-repl. Labels, ranks, line extraction, redeals and uncertainty. Stock vocabulary ids throughout."""
import re
from collections import Counter
import subprocess
import torch

PUNCT = frozenset('~＊。，？！\n ')
PARTICLES = '了呢啊呀嗎吧啦嘛也兮的著過麼'
# After removing initial or zero-initial spelling, directly map the printed final.
# Palatals + u = ü. Tongue-tip -i is a distinct rhyme. Medials within each group merge.
SPELL = ['a ia ua', 'o uo', 'e', 'ie üe', 'apical', 'er', 'i', 'ei ui uei', 'ai uai',
         'u', 'ü', 'ou iu iou', 'ao iao', 'an ian uan üan', 'en in un uen ün',
         'ang iang uang', 'eng ing ueng', 'ong iong']
CLASS = {s:g for g, pool in enumerate(SPELL) for s in pool.split()}


def split_reading(s):
    syl = s.lower().replace('v', 'ü').rstrip('12345')
    tone = int(s[-1]) if s[-1].isdigit() else 5
    onset = re.match(r'zh|sh|ch|[bpmfdtnlgkhjqxrzcsyw]|', syl).group()
    tail = syl[len(onset):]
    if onset == 'y':
        onset = ''
        if tail.startswith('u'):
            tail = 'ü' + tail[1:]
        elif not tail.startswith('i'):
            tail = 'i' + tail
    elif onset == 'w':
        onset = ''
        if tail != 'u':
            tail = 'u' + tail
    elif onset in ('j', 'q', 'x') and tail.startswith('u'):
        tail = 'ü' + tail[1:]
    elif tail == 'i' and onset in ('zh', 'ch', 'sh', 'z', 'c', 's', 'r'):
        tail = 'apical'
    return syl, onset, tone, CLASS[tail]


def compact(seq):
    codes = {}
    return torch.tensor([codes.setdefault(x, len(codes)) for x in seq], dtype=torch.long)


def pronunciations(m, source=None):
    han = [x for x in m.vocab if x not in PUNCT]
    if source is not None:
        table = {}
        for line in source.read_text().splitlines():
            if line and not line.startswith('#'):
                c, value, _ = line.split('\t')
                table[c] = value
        assert set(table) == set(han) and len(han) == 376
    else:
        rule = 'Han-Latin; Latin-NumericPinyin'
        cmd = subprocess.run(['uconv', '-x', rule], input='\n'.join(han)+'\n',
                             text=True, capture_output=True, check=True)
        table = dict(zip(han, cmd.stdout.strip().splitlines(), strict=True))
        print('independent ICU readings via', rule, subprocess.check_output(['uconv','--version'], text=True).strip())
    readings, good = [], []
    for c in han:
        try:
            readings.append(split_reading(table[c]))
            good.append(m.id[c])
        except (KeyError, IndexError, ValueError):
            if source is not None:
                raise
            print('ICU not classified', c, table[c])
    idx = torch.tensor(good)
    sy, on, tone, cl = zip(*readings)
    labels = torch.full((len(m.vocab),), -1, dtype=torch.long)
    labels[idx] = torch.tensor(cl)
    print(('D15' if source else 'ICU'), 'classified', len(idx), 'rhyme classes', len(set(cl)))
    return idx, compact(sy), compact(on), compact(tone), labels, table


def cosines(rows):
    u = torch.nn.functional.normalize(rows.T.contiguous(), dim=1)
    return u @ u.T


def geometry(pron, sims, seed=None):
    ids, sy, on, tone, lab, _ = pron
    l, r = torch.triu_indices(len(ids), len(ids), 1)
    keep = sy[l] != sy[r]
    print('geometry nonhomophone pairs', int(keep.sum()), 'excluded', int((~keep).sum()))
    l, r = l[keep], r[keep]
    def rank_sum(score):
        # Number of smaller scores plus half of the equal scores; for a positive,
        # subtract its expected contribution against all the other positives.
        ordered = score.sort().values
        rank = (torch.searchsorted(ordered, score) + torch.searchsorted(ordered, score, right=True)) * .5
        def auc(y):
            pos = y[l] == y[r]
            n = int(pos.sum())
            return (float(rank[pos].sum()) - .5*n*n)/(n*(len(pos)-n)), n
        return auc
    a = rank_sum(sims[ids[l], ids[r]])
    scores = []
    for desc, y in [('rhyme', lab[ids]), ('initial', on), ('tone', tone)]:
        val, n = a(y)
        print(f'AUC same {desc}: {val:.3f} ({n} pairs) full={val:.8f}')
        scores.append(val)
    won = False
    if seed is not None:
        g = torch.Generator().manual_seed(seed)
        y = lab[ids]
        null = torch.tensor([a(y[torch.randperm(y.numel(), generator=g)])[0] for _ in range(1000)])
        print(f'H1 label shuffles: n=1000 seed={seed} mean={null.mean():.6f} max={null.max():.6f}')
        won = scores[0] > max(.80, *scores[1:], float(null.max()))
    return scores, won


def sheet(m, pron):
    d = m.W['descriptors']
    flags = d[:96] > .3
    gap = d[:96].masked_fill(~flags, torch.inf).amin(1) - d[:96].masked_fill(flags,-torch.inf).amax(1)
    recon = 2. * flags / flags.sum(0).double().clamp_min(1).sqrt()
    recon -= recon.mean(1, keepdim=True)
    print(f'tags rows 0-95 clean={int((gap>=.30).sum())} marks={int(flags.sum()):,} tagged={int(flags.any(0).sum())} gap_min={gap.min():.7f} reconstruction_max_error={(recon-d[:96]).abs().max():.2g}')
    row48 = m.decode(torch.where(flags[48])[0])
    names = '聲梨枝衣歌答返月暖盈點影紙樂等聽玉'
    print(f'row 48 n={len(row48)} {row48}, overlap with D15 main names {len(set(names)&set(row48))}/{len(names)}')
    tied = {}
    for name, v in m.W.items():
        counts = v.unique(return_counts=True)[1]
        tied[name] = 1 - int((counts==1).sum())/v.numel()
    keys = sorted(k for k,v in tied.items() if v >= .50)
    size = sum(m.W[k].numel() for k in keys)
    nall = sum(x.numel() for x in m.W.values())
    print(f'tie fingerprint n_tensors={len(tied)} n_values={nall:,} >=0.50={size:,} rest={nall-size:,}',
          ' '.join(f'{k}:{tied[k]:.4f}' for k in keys), f'max other={max(tied[k] for k in tied if k not in keys):.4f}')
    s = cosines(d[96:])
    print('sound-sheet rows 96-127')
    scores, _ = geometry(pron, s)
    ok = (int((gap>=.30).sum()) == 96 and int(flags.sum()) == 1245 and int(flags.any(0).sum()) == 383
          and len(row48) == 22 and len(set(names)&set(row48)) == 11 and size == 147456
          and keys == ['bias', 'descriptors', 'position.0', 'position.1', 'position.2']
          and [f'{x:.3f}' for x in scores] == ['0.998', '0.672', '0.647'])
    ids, sy, _, _, labels, _ = pron
    i, j = torch.triu_indices(len(ids), len(ids), 1)
    positives = int(((sy[i] != sy[j]) & (labels[ids[i]] == labels[ids[j]])).sum())
    return s, ok and positives == 4182


def extract(m, poems):
    # Every row of raw/kept: poem, prior token id, following token id.
    # Slots: poem, cue index, next line's penultimate Han index (-1 absent), ending index.
    ends, raw, kept, slots = Counter(), [], [], []
    for z, text in enumerate(poems):
        prev, line, seen, first = None, [], set(), True
        for t, c in enumerate(text):
            if c not in PUNCT:
                line.append(t)
            elif c in '。？！\n~':
                if line:
                    y = m.id[text[line[-1]]]
                    ends[y] += 1
                    if prev is not None:
                        x = m.id[text[prev]]
                        raw.append((z,x,y))
                        if first:
                            slots.append((z,prev,line[-2] if len(line)>1 else -1,line[-1]))
                            first = False
                        pair = (min(x,y),max(x,y))
                        if x != y and pair not in seen:
                            kept.append((z,x,y))
                            seen.add(pair)
                    prev = line[-1]
                    line = []
                if c == '~':
                    prev = None
    return ends, torch.tensor(raw), torch.tensor(kept), slots


def recount(m, poems, result):
    # Independent parsing by split and regex; also verify the exact orientation and order.
    nlines = 0
    total_raw, total_kept = [], []
    for z, text in enumerate(poems):
        final = text.split('~')
        earlier = set()
        for j, stanza in enumerate(final):
            lines = re.split('[。？！\n]', stanza)
            if j == len(final)-1:
                lines.pop()
            cleaned = [x.replace('，','').replace(' ','') for x in lines]
            seq = [m.id[x[-1]] for x in cleaned if x]
            nlines += len(seq)
            for x, y in zip(seq, seq[1:]):
                total_raw.append([z,x,y])
                if x!=y and frozenset((x,y)) not in earlier:
                    total_kept.append([z,x,y])
                earlier.add(frozenset((x,y)))
    assert (nlines == sum(result[0].values()) and total_raw == result[1].tolist()
            and total_kept == result[2].tolist())
    print(f'GATE split/scan parse agreement lines={nlines} raw={len(total_raw)} kept={len(total_kept)}')


def identities(raw):
    a, b = raw[:,1:].T
    count = int((a==b).sum())
    marginal = float(torch.bincount(a,minlength=384) @ torch.bincount(b,minlength=384))/len(raw)**2
    print(f'identical {count}/{len(raw)} = {count/len(raw):.4%} vs {marginal:.4%} raw chance; {count/len(raw):.1%} vs {marginal:.1%} ratio={count/(len(raw)*marginal):.4f}')
    return count, marginal


def omit(kept, ids):
    mask = torch.ones(384, dtype=torch.bool)
    mask[ids] = False
    return kept[mask[kept[:,1]] & mask[kept[:,2]]]


def deals(kept, labels, s, seed, name=None):
    # Original Monte Carlo test; use torch seed and a new randperm per deal for replay.
    g = torch.Generator().manual_seed(seed)
    x,y = kept[:,1:].T.contiguous()
    n = len(x)
    assert n and (x != y).all() and (labels[x] >= 0).all() and (labels[y] >= 0).all()
    hits = int((labels[x]==labels[y]).sum())
    t = float(s[x,y].mean())
    lookup = s.clone().fill_diagonal_(0)
    same = (labels[:,None]==labels).fill_diagonal_(False)
    c, r = [], []
    for offset in range(0,2000,20):
        new = y[torch.stack([torch.randperm(n, generator=g) for _ in range(20)])]
        nvalid = (new!=x).sum(1).double()
        c.append(lookup[x,new].sum(1) / nvalid)
        r.append(same[x,new].sum(1) / nvalid)
    c, r = torch.cat(c), torch.cat(r)
    base, thresh, freq = float(c.mean()), float(c.quantile(.95)), float(r.mean())
    if name:
        print(f'{name} n={n} hits={hits} deals=2000 seed={seed} same_class={hits/n:.4f} vs {freq:.4f} ({hits/n:.1%} vs {freq:.1%}); T={t:.4f} vs {base:.4f} 95th={thresh:.4f} ({t:.3f} vs {base:.3f} bar {thresh:.3f}); H2={"PASS" if t>thresh else "FAIL"} higher_or_equal={int((c>=t).sum())}')
    return [hits/n, freq, t, base, thresh], t>thresh


def resamples(n, g, how_many=2000):
    # Multiplicities, row 0 is the actual data, subsequent rows are bootstraps.
    w = torch.zeros((how_many+1, n))
    for chunk in w[1:].split(100):
        draws = torch.randint(n, chunk.shape, generator=g)
        chunk.scatter_add_(1, draws, torch.ones_like(chunk))
    w[0].fill_(1)
    return w


def interval(name, draws):
    p = [float(draws[0]), float(draws[1:].quantile(.025)), float(draws[1:].quantile(.975))]
    print(f'{name} = {p[0]:.6f} [{p[1]:.6f}, {p[2]:.6f}]')
    return p


def block_stats(kept, lab, sim, w, name):
    ix,x,y = kept.T
    blocks = ix//40
    groups = w.shape[1]
    def counts(u):
        raw = torch.bincount(blocks*384+u, minlength=groups*384)
        return w @ raw.reshape(groups,384).double()
    def per_block(u):
        return w @ torch.bincount(blocks, weights=u.double(), minlength=groups)
    a,b = counts(x),counts(y)
    n = a.sum(1)
    denom = n*n-(a*b).sum(1)
    def chance(K):
        return ((a @ K.double().clone().fill_diagonal_(0))*b).sum(1)/denom
    e = chance(lab[:,None]==lab)
    r = per_block(lab[x]==lab[y])/n
    t = per_block(sim[x,y])/n
    t0 = chance(sim)
    print(f'{name}: observed hits={int((lab[x]==lab[y]).sum())}/{len(x)} expected={float(n[0]*e[0]):.3f} exact redeal (product marginals excluding identities)')
    interval(name+' rate',r); interval(name+' chance',e)
    interval(name+' rhyme minus chance (pp)',100*(r-e))
    interval(name+' T minus chance', t-t0)
    return interval(name+' tilt',r/e)


def random_labels(kept, lab):
    # Hold the poems/lexicon fixed; change which words count as a rhyme.
    g = torch.Generator().manual_seed(151205)
    _, x,y = kept.T
    han = torch.where(lab>=0)[0]
    a,b = (torch.bincount(u,minlength=384).double() for u in (x,y))
    d = (a*b).sum()
    n = x.numel()
    edges, count = (384*x+y).unique(return_counts=True)
    i,j = edges//384, edges%384
    values = []
    for _ in range(2000):
        l = lab.clone()
        l[han] = lab[han[torch.randperm(len(han),generator=g)]]
        e = torch.bincount(l[han],a[han]) @ torch.bincount(l[han],b[han])
        hit = count[l[i]==l[j]].sum()
        values.append(float((hit.double()/n)*(n*n-d)/(e-d)))
    return torch.tensor(values)
