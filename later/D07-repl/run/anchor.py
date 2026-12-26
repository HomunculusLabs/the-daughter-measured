"""Original anchors via stock RMS boundary taps. Imported by analyze.py; no D07 code imported."""
import sys
sys.dont_write_bytecode = True
import json
import hashlib
import copy
from pathlib import Path
from time import monotonic

HERE = Path(__file__).resolve().parent
assert Path.cwd() == HERE
sys.path.insert(0, str(HERE.parents[1] / 'tools'))
from common import WDIR, load
import daughter
import torch as t

WFILE = Path(WDIR) / 'model.safetensors'
EXPECTED = '7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
REG = 'ac4dccb3348a506aee49990d345740059fd09500f431801a4e18f228e3cc3798'
OLD = HERE.parent / '20261224-wave1-D07' / 'output.txt'
OLD_SHA = '2ca4226484130a8eb3e9885c384c88a86135c3a2ebd7541b59c6d429c848b20b'
PROBE = '~今夜的月色真好，我想你。~春風吹落梨花雪，你在哪裏？'
CHECKS = [PROBE, (PROBE * 10)[:128]]
DEPTH = ('input', 'L0', 'L1', 'final')
OLD_MEANS = (7.8, 11.3, 14.2, 16.4)
FRESH_START = 737102501
FRESH_N = 300


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def integrity(when):
    w, r = sha(WFILE), sha('PREREG.md')
    print(when, 'weights sha256', w)
    print(when, 'PREREG.md sha256', r)
    assert w == EXPECTED and r == REG


def rng(seed):
    return t.Generator(device='cpu').manual_seed(seed)


def fvec(v, digits=1):
    return ' / '.join(f'{float(n):.{digits}f}' for n in v)


def peak(x):
    assert t.isfinite(x).all()
    return float(x.abs().max())


def flat(x):
    return x.reshape(-1, x.shape[-1])


def center(x):
    a = flat(x)
    return a - a.mean(dim=0)


def sv_pr(x):
    ev = t.linalg.svdvals(center(x)).square()
    return ev.sum().square() / ev.square().sum()


def sv_row(states):
    return t.stack([sv_pr(y) for y in states])


def grab(m, seq):
    """Observe the three residual streams pre-norm and the last normalized value."""
    norms = []
    real = daughter.rms_norm
    def observe(h):
        ans = real(h)
        norms.append((h, ans))
        return ans
    daughter.rms_norm = observe
    try:
        p = m.forward(seq)
    finally:
        daughter.rms_norm = real
    assert len(norms) == 5
    a, _, b, _, (c, d) = norms
    return (a[0], b[0], c, d), p


def text_set(m, first, n, dest):
    start = monotonic()
    rows = []
    with open(dest, 'w', encoding='utf-8') as out:
        for ix, seed in enumerate(range(first, first+n), 1):
            s = m.generate('~', 80, temperature=0.85, seed=seed)
            ids = m.encode(s)
            assert len(ids) == 81 and ids[0] == 0 and 1 not in ids and s == m.decode(ids)
            rows.append(ids)
            out.write(json.dumps({'seed': seed, 'text': s}, ensure_ascii=False) + '\n')
            if ix % 25 == 0:
                out.flush()
                print(f'generated {dest}: {ix}/{n} ({monotonic()-start:.1f} s)')
    print(f'{dest} seeds {first}..{first+n-1}; {n} poems, temp 0.85, prompt ~ + 80 = 81; sha256 {sha(dest)}')
    return t.tensor(rows, dtype=t.long)


def matrix_nulls(emb, ids, first, n, measure):
    lengths = t.linalg.vector_norm(center(emb), dim=1, keepdim=True)
    draws = []
    for seed in range(first, first+n):
        z = t.randn(emb.size(), generator=rng(seed), dtype=t.float64)
        z *= lengths / t.linalg.vector_norm(z, dim=1, keepdim=True)
        draws.append(t.stack((measure(z), measure(z[ids]))))
    return t.stack(draws)


def scrambled(weights, seed):
    # Separate mapping, new storage for each permuted layer tensor. Preserve order.
    g = rng(seed)
    permuted = dict(weights)
    for name in weights:
        if name.split('.')[0] == 'layers':
            w = weights[name]
            permuted[name] = w.ravel().index_select(0, t.randperm(w.numel(), generator=g)).view_as(w)
    return permuted


def within(x, seq):
    # SSW / (N-K) divided by SST / (N-1), computed on the pooled rows.
    ids = seq.flatten()
    n = len(ids)
    counts = t.bincount(ids, minlength=384)
    k = int((counts > 0).sum())
    values = center(x)
    sums = values.new_zeros((len(counts), values.size(-1)))
    sums.index_add_(0, ids, values)
    err = values - sums[ids] / counts[ids, None]
    return (err.square().sum() / (n-k)) / (values.square().sum() / (n-1))


def bars(blocks):
    h2 = blocks.amax(dim=-1) <= 32
    h3 = (blocks[..., 1:3] >= 1.10 * blocks[..., :1]).all(dim=-1)
    return h2, h3


def anchor(m):
    print('\nPHASE 1. runs/20261224-wave1-D07 — stock generation, tapped stock states, SVD')
    print('Reference output.txt sha256', sha(OLD))
    assert sha(OLD) == OLD_SHA
    ref = OLD.read_text(encoding='utf-8')
    results = []
    def match(label, actual, target):
        hit = actual == target
        print('anchor', label + ':', actual, 'MATCH' if hit else ('MISMATCH vs '+str(target)))
        results.append(hit)

    e = m.embed
    assert e.device.type == 'cpu' and e.shape == (384, 128) and e.dtype == t.float64
    print('PR order input / L0 / L1 / final. Embedding 384 × 128')
    basis = t.eye(128, dtype=t.float64)[:10]
    equal = t.cat((basis, -basis))
    line = t.stack((-basis[0], basis[0], 2*basis[0]))
    match('equal axes, line PR', fvec([sv_pr(equal),sv_pr(line)],6),'10.000000 / 1.000000')
    dict_pr = sv_pr(e)
    match('dictionary PR', f'{dict_pr:.1f}', '42.3')
    print('dictionary unrounded', f'{dict_pr:.12f}')
    ids = text_set(m, 1, 100, 'anchor.jsonl')
    first = m.decode(ids[0].tolist())
    print('seed 1', first)
    match('first poem exact', first == ref.split('first poem (seed 1), for reference:\n')[1].splitlines()[0], True)
    main = ids[:10]
    match('main positions / types', (main.numel(), len(t.unique(main))), (810,129))
    tabs = matrix_nulls(e, main, 1000, 20, sv_pr)
    match('matched null means (dictionary / input), 20 draws 1000..1019', fvec(tabs.mean(0)), '93.9 / 11.8')
    print('null min', fvec(tabs.amin(0)), 'max', fvec(tabs.amax(0)))
    power = []
    for seq in [t.tensor([m.encode(s)]) for s in CHECKS] + list(ids.split(10)):
        states, lp = grab(m, seq)
        power.append(peak(lp - m.forward(seq)))
    match('max tap vs stock logP (probe/128/100 poems)', max(power), 0.0)
    layers = []
    for block in ids.split(10):
        sample, _ = grab(m, block)
        layers.append(sample)
    full = tuple(t.cat(chunks) for chunks in zip(*layers))
    main_states = layers[0]
    preferr = 0.
    for end in range(1,82):
        sp, _ = grab(m, ids[:1, :end])
        preferr = max(preferr, *(peak(s[0,-1] - y[0,end-1]) for s,y in zip(sp, main_states)))
    print('seed 1 max last-prefix state gap', f'{preferr:.3e}')
    match('causality <1e-8', preferr < 1e-8, True)
    block_pr = t.stack([sv_row(states) for states in layers])
    row = block_pr[0]
    match('main PR', fvec(row), '8.1 / 11.6 / 14.3 / 16.7')
    match('main ratios', fvec(row[1:]/row[0], 2), '1.45 / 1.78 / 2.07')
    match('ten block means', fvec(block_pr.mean(0)), fvec(OLD_MEANS))
    match('pooled 100', fvec(sv_row(full)), '8.0 / 11.7 / 14.8 / 17.2')
    h2,h3 = bars(block_pr)
    match('H2 / H3 blocks of 10', (int(h2.sum()),int(h3.sum())), (10,10))
    h1 = bool(30 <= dict_pr <= 75)
    rel = t.stack((dict_pr, row[0])) / tabs.mean(0)
    no_structure = bool(((rel-1).abs() <= .1).all())
    n_true = sum([h1, bool(h2[0]), bool(h3[0])])
    outcome = 'NO STRUCTURE' if no_structure else ('SUPPORTED' if n_true == 3 else 'PARTIALLY' if n_true else 'REFUTED')
    print('main null ratios', fvec(rel,2), 'H1,H2,H3', h1, bool(h2[0]), bool(h3[0]), 'NO STRUCTURE', no_structure)
    match('original verdict', outcome, 'SUPPORTED')
    print('SECONDARY ANCHORS (not extra gates)')
    a = m.W['input.word'].T
    b = (m.W['input.meaning'] @ m.W['descriptors']).T
    for label, comp in [('own',a),('projected',b)]:
        print(f'{label} PR {sv_pr(comp):.1f}; variance {center(comp).square().sum()/center(e).square().sum():.1%}')
    for label, values in zip(DEPTH, main_states):
        eig = t.linalg.svdvals(center(values)).square()
        print(f'{label} top-axis {eig[0]/eig.sum():.1%}; adjusted within {within(values,main):.1%}')
    print('omit 。 positions after forward', fvec(sv_row([v[main != m.id['。']] for v in main_states])))
    alone = grab(m, t.arange(len(e))[:,None])[0]
    print('isolated, original frequencies', fvec(sv_row([y[:,0][main] for y in alone])))
    ctrls = []
    other = copy.copy(m)
    for seed in range(3000,3020):
        other.W = scrambled(m.W, seed)
        ctrls.append(sv_row(grab(other, main)[0]))
    bank = t.stack(ctrls)
    print('layer cell shuffles (20) mean', fvec(bank.mean(0)), 'min', fvec(bank.amin(0)), 'max', fvec(bank.amax(0)))
    print('PRIMARY ANCHOR', sum(results), 'of', len(results), 'PASS' if all(results) else 'FAILED')
    return all(results)
