"""D79: actual activation exchanges on identical prefixes. See PREREG.md.
Run here: dispatcher/dpy analyze.py
Reads stock model and archived poems, writes output.txt, event tables and ritual here.
"""
import sys
sys.dont_write_bytecode = True
import gzip
import hashlib
import itertools
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace

RUN = Path(__file__).resolve().parent
assert Path.cwd() == RUN
sys.path.insert(0, str(RUN.parent.parent))
from tools.common import WDIR, load, poem
from daughter import Daughter, rms_norm
import torch

torch.set_grad_enabled(False)
F = torch.float64
START = time.monotonic()
WEIGHTS = Path(WDIR) / 'model.safetensors'
SHA = '7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
FILES = {
    'anchor': ('20261224-wave4-D32/poems-intact.txt.gz', 16000, 32000001, 0.85,
               'baccbec19cb9169cf7f8efb04c185da12d351652698568a96770b70599f9252f'),
    'main': ('20261224-wave4-D26/corpus.jsonl.gz', 20000, 26000001, 0.85,
             '4bf375461793ae262a0c22bc71847e7ecb7c20eeaf3157ac65d8ede03961702f'),
    'warm': ('20261224-wave4-D26/corpus-t1.jsonl.gz', 10000, 26100001, 1.0,
             '6f52e49f8181fdd806cc0f9cdad0f1901b46c8677948e1308264fbbfda32a112')}
BATCH, BOOTS = 40, 4000
TRIO = [64, 51, 117]


def log(*args):
    print(*args, file=report)


def progress(s):
    print(f'[{time.monotonic()-START:.1f}s] {s}', flush=True)


def check(ok, msg):
    if not ok:
        log('GATE FAILED:', msg, 'BLOCKED')
        raise RuntimeError(msg)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def err(x, y):
    return float((x - y).abs().max())


def setup():
    global m, W, O0, O1, read64, V, width, half, ting, jian, star, dream
    log('D79 — path-patching the two-step seeing circuit: L0 n25 → L1 n64 → 見 on 聽')
    log('run', RUN.name, 'PREREG.md sha256', digest(RUN / 'PREREG.md'))
    log('analyze.py sha256', digest(RUN / 'analyze.py'))
    log('model.safetensors sha256 start', digest(WEIGHTS))
    check(digest(WEIGHTS) == SHA, 'wrong stock weights')
    try:
        m = load(threads=1)
    except Exception as ex:
        log('blocked: model load', repr(ex))
        raise
    W = m.W
    V, width = m.c['vocab'], m.c['width']
    half = width // 2
    O0, O1 = W['layers.0.second'].T, W['layers.1.second'].T
    read64 = W['layers.1.first'][64]
    ting, jian, star, dream = [m.id[ch] for ch in '聽見＊夢']
    check((V, width, m.c['heads'], m.c['layers'], star) == (384, 128, 2, 2, 1), 'unexpected architecture')
    check(m.embed.device.type == 'cpu' and torch.get_num_threads() == 1 and m.embed.dtype == F, 'cpu / threads / dtype')
    log('Environment', torch.__version__, m.embed.dtype, m.embed.device, 'threads', torch.get_num_threads(), 'nice', os.nice(0))
    log('vocab', V, 'width', width, 'ids 聽 見 ＊ 夢', ting, jian, star, dream)
    log('D32 anchor, independent D26 stock test. Mask ＊ after mixing pointer, before temperature softmax. All positions 0..79 eligible.')


def corpus(name):
    rel, N, first, temp, sha = FILES[name]
    p = RUN.parent / rel
    got = digest(p)
    check(sha == got, 'hash '+rel)
    with gzip.open(p, 'rt', encoding='utf8') as f:
        lines = ([line.rstrip('\n').replace('⏎', '\n') for line in f] if name == 'anchor'
                 else [json.loads(line) for line in f])
    x = torch.tensor([m.encode(s) for s in lines])
    check(x.shape == (N, 81) and bool((x[:, 0] == m.id['~']).all()) and not bool((x == star).any()), 'corpus '+name)
    probes = sorted({0, N//4, N//2, 3*N//4, N-1})
    hits = sum(poem(m, first+i, temperature=temp) == lines[i] for i in probes)
    log(f'{name}: {rel} sha256 {got}\n  N={N} seeds={first}..{first+N-1}, ~ + 80, temperature={temp}, stock generate match {hits}/{len(probes)}')
    check(hits == len(probes), 'stock writer '+name)
    return x


def heads(x, layer):
    h = rms_norm(x)
    out = 0
    for i in range(m.c['heads']):
        n = f'layers.{layer}.heads.{i}'
        a = m._scores(h, n, i).softmax(-1)
        out = out + (a @ (h @ W[n+'.v'].T)) @ W[n+'.o'].T
    return out


def act(x, layer):
    return (rms_norm(x) @ W[f'layers.{layer}.first'].T).relu()


def layer1(x):
    h = heads(x, 1)
    y = x + h
    a = act(y, 1)
    w = a @ O1
    return SimpleNamespace(x=x, h=h, y=y, a=a, w=w, z=y+w)


def pair(ids):
    x = m.embed[ids]
    y0 = x + heads(x, 0)
    a0 = act(y0, 0)
    x1 = y0 + a0 @ O0
    write25 = a0[..., 25:26] * O0[25]
    return a0[..., 25], layer1(x1), layer1(x1 - write25)


def patched(base, donor, cols):
    # Receiver is post-ReLU. Siblings and skip stay strictly at base. Return the
    # pre-final-norm trajectory, not an already-normalized change in logits.
    if cols is None:
        return base.y + donor.w
    return base.z + (donor.a[..., cols] - base.a[..., cols]) @ O1[cols]


def silence64(base):
    return base.z - base.a[..., 64:65] * O1[64]


class Readout:
    def __init__(self, ids, temp, everywhere=False):
        self.ids, self.temp = ids, temp
        self.b, self.t = (torch.ones_like(ids, dtype=torch.bool) if everywhere else ids == ting).nonzero(as_tuple=True)
        self.hist = ids[self.b]
        self.T = ids.shape[1]

    def at(self, field):
        return field[self.b, self.t]

    def mix(self, qstate, scores):
        logits = qstate @ m.unembed.T + W['bias'][self.t]
        dist = torch.cat([logits, scores], -1).softmax(-1)
        lp = dist[:, :V].scatter_add(1, self.hist, dist[:, V:]).log()
        lp[:, star] = -torch.inf
        return (lp / self.temp).softmax(-1)

    def full(self, z):
        f = rms_norm(z)
        return self.mix(self.at(f), self.at(m._scores(f, 'pointer', 2)))

    def p(self, z):
        return self.full(z)[:, jian].clone()

    def current_only(self, z, base):
        # Only the target position is replaced; every earlier key stays at base.
        f = rms_norm(self.at(z))
        key = rms_norm(base) @ W['pointer.k'].T
        hist = torch.cat([torch.nn.functional.pad(key[:, :-1, :half], (0, 0, 1, 0)), key[..., half:]], -1)[self.b]
        hist[torch.arange(len(self.t)), self.t, half:] = (f @ W['pointer.k'].T)[:, half:]
        s = (hist @ (f @ W['pointer.q'].T).unsqueeze(-1)).squeeze(-1) / width**0.5 + W['position.2'][self.t, :self.T]
        s.masked_fill_(torch.arange(self.T) > self.t[:, None], -torch.inf)
        return self.mix(f, s)[:, jian].clone()


def stock_cut(layer, j):
    # Different implementation from pair() and silence64(), entirely in memory.
    key = f'layers.{layer}.second'
    weights = dict(W)
    weights[key] = W[key].clone()
    weights[key][:, j] = 0
    return Daughter(weights, {'config': m.c, 'vocab': m.vocab})


class Hook(dict):
    # Stock forward writes cache before applying the output matrix. Intercept
    # only that write, without touching weights, to test our additive patcher.
    def __init__(self, donor, cols):
        self.donor, self.cols = donor, cols

    def __setitem__(self, name, a):
        if name == 'layers.1.mlp':
            a[..., self.cols] = self.donor[..., self.cols]
        super().__setitem__(name, a)


def sample(lp, temp):
    masked = lp.clone()
    masked[..., star] = -torch.inf
    return (masked / temp).softmax(-1)


def anchor_test(pages):
    hit = (pages[:, :-1] == ting).any(1)
    p = pages[hit][:400, :-1]
    c25, c64 = stock_cut(0, 25), stock_cut(1, 64)
    vals = []
    largest = dict(stock=0., off25=0., off64=0., selfpatch=0., current=0., rescue=0., knockout=0., fullMLP=0.)
    for j, ids in enumerate(p.split(BATCH)):
        r = Readout(ids, 0.85)
        a, C, D = pair(ids)
        clean, dirty, off64 = [r.full(z) for z in (C.z, D.z, silence64(C))]
        vals.append(torch.stack([x[:, jian] for x in (clean, dirty, off64)], 1))
        if j:
            continue
        for label, model, result in [('stock', m, clean), ('off25', c25, dirty), ('off64', c64, off64)]:
            largest[label] = err(result, sample(r.at(model.forward(ids)), r.temp))
        largest['selfpatch'] = err(r.full(patched(C, C, [64])), clean)
        largest['current'] = err(r.current_only(D.z, D.z), dirty[:, jian])
        # Individual, genuinely truncated prefixes; independent stock cache-hook
        # route also tests for accidental use of any future states in the batch.
        test = [('rescue', c25, m, [64], r.full(patched(D, C, [64]))),
                ('knockout', m, c25, [64], r.full(patched(C, D, [64]))),
                ('fullMLP', c25, m, slice(None), r.full(patched(D, C, None)))]
        for k, (b, t) in enumerate(zip(r.b.tolist(), r.t.tolist())):
            prefix = ids[b:b+1, :t+1]
            for label, host, src, cols, result in test:
                cache = {}
                src.forward(prefix, cache)
                ref = host.forward(prefix, Hook(cache['layers.1.mlp'], cols))
                largest[label] = max(largest[label], err(result[k], sample(ref[0, -1], r.temp)))
        log(f'CHECK reader full distributions: {len(ids)} anchor poems, {len(r.t)} individual truncated prefixes for both patches and full MLP rescue')
        log('max abs errors: ' + ' '.join(f'{k}={v:.3e}' for k,v in largest.items()))
        check(max(largest.values()) < 1e-9, 'stock/hook checks')
    v = torch.cat(vals)
    pc, pd, pu = v.mean(0).tolist()
    got = [f'{pc:.4f}', f'{pc-pd:+.4f}', f'{pc-pu:+.4f}']
    log(f'D32 S4 first {len(p)} eligible poems: {len(v)} steps on 聽, P(見) {got[0]}, L0 n25 drop {got[1]}, L1 n64 drop {got[2]}')
    check(len(v) == 773 and got == ['0.4076', '+0.0445', '+0.0523'], 'D32 S4 anchor')
    log('GATES: anchor and reader PASS, tolerance 1e-9')
    progress('D32, reader and path checks pass')


def allocation(r, C, D, pc, pd, rescue_all, knockout_all):
    # Bit 0 residual, 1 attention, 2 MLP; bit=1 selects clean. Last readout
    # including RMS, scatter and pointer is recomputed on the hybrid trajectory.
    v = {0: pd, 7: pc}
    for mask in range(1, 7):
        x, h, w = [(D, C)[(mask >> i) & 1] for i in range(3)]
        v[mask] = r.p(x.x + h.h + w.w)
    pieces = [torch.zeros_like(pc) for _ in range(3)]
    for perm in itertools.permutations(range(3)):
        prev = 0
        for i in perm:
            now = prev | (1 << i)
            pieces[i] += (v[now] - v[prev]) / 6
            prev = now
    e = max(err(sum(pieces), pc-pd), err(v[4], rescue_all), err(v[3], knockout_all))
    check(e < 1e-9, 'three-factor allocation')
    return dict(zip(['phi_residual', 'phi_attention', 'phi_MLP'], pieces)), e


def direct_edge(r, a25, C, D, out, directions):
    # At n64's input: remove ONLY the direct residual (xd), ONLY the change
    # via both heads (xh), or both (=D). Everything else in the host is C.
    xd, xh = D.x + C.h, C.x + D.h
    def pre(x):
        return rms_norm(x) @ read64
    def replay(x):
        return r.p(C.z + (pre(x).relu() - C.a[..., 64]).unsqueeze(-1) * O1[64])
    pkd, pkh = replay(xd), replay(xh)
    out['K_direct_only'] = out['C'] - pkd
    out['K_heads_only'] = out['C'] - pkh
    out['K_direct_split'] = (out['K_direct_only'] + pkh - out['C_with_D64']) / 2
    out['K_heads_split'] = (out['K_heads_only'] + pkd - out['C_with_D64']) / 2
    check(err(out['K_direct_split'] + out['K_heads_split'], out['K']) < 1e-9, 'n64 input split')
    # Exact sequential raw projection then normalization decomposition of the
    # clean-minus-direct-cut preactivation at n64 (before ReLU).
    y, d = r.at(C.y), r.at(xd)
    den = (y.square().mean(-1) + 1e-6).sqrt()
    den_d = (d.square().mean(-1) + 1e-6).sqrt()
    out['pre_projection'] = ((y-d) @ read64) / den
    out['pre_RMS'] = (d @ read64) * (den.reciprocal() - den_d.reciprocal())
    out['pre_direct'] = pre(y) - pre(d)
    out['act_direct'] = pre(y).relu() - pre(d).relu()
    check(err(out['pre_projection']+out['pre_RMS'], out['pre_direct']) < 1e-9, 'preactivation split')
    # Matched-direction controls for the direct edge, same moments/lengths;
    # use the quadratic form for the exact new RMSs to avoid a large 3D cube.
    dirs = O0 / O0.norm(dim=1, keepdim=True) * O0[25].norm()
    ax = r.at(a25)[:, None]
    norm2 = y.square().sum(1, keepdim=True) - 2*ax*(y @ dirs.T) + ax.square()*dirs.square().sum(1)
    pre_d = ((y @ read64)[:, None] - ax*(dirs @ read64)) / (norm2/width + 1e-6).sqrt()
    effects = pre(y).relu()[:, None] - pre_d.relu()
    check(err(effects[:, 25], out['act_direct']) < 1e-9, 'matched direction true sender')
    directions.add_(effects.sum(0))


def score_events(ids, temp, detailed, directions):
    r = Readout(ids, temp)
    a25, C, D = pair(ids)
    pc, pd, off = r.p(C.z), r.p(D.z), r.p(silence64(C))
    zr, zk = patched(D, C, [64]), patched(C, D, [64])
    pr, pk = r.p(zr), r.p(zk)
    ac, ad = r.at(C.a[..., 64]), r.at(D.a[..., 64])
    out = dict(C=pc, D=pd, off64=off, D_with_C64=pr, C_with_D64=pk, T=pc-pd, U=pc-off, R=pr-pd, K=pc-pk,
               a25=r.at(a25), a64C=ac, a64D=ad, a64diff=ac-ad, on25=(r.at(a25)>0).double(),
               on64C=(ac>0).double(), on64D=(ad>0).double(), up64=(ac-ad>1e-12).double(), down64=(ac-ad < -1e-12).double())
    out['H'] = (out['R'] + out['K']) / 2
    out['bypass'] = out['T'] - out['H']
    out['H_pos'] = (out['H']>1e-12).double()
    out['H_neg'] = (out['H']< -1e-12).double()
    out['H_abs'] = out['H'].abs()
    e = 0.
    if detailed:
        out['D_off64'] = r.p(silence64(D))
        out['U_dirty'] = pd - out['D_off64']
        out['R_now'] = r.current_only(zr, D.z) - pd
        out['K_now'] = pc - r.current_only(zk, C.z)
        out['H_now'] = (out['R_now'] + out['K_now']) / 2
        out['H_prev_keys'] = out['H'] - out['H_now']
        for name, cols in [('51', [51]), ('117', [117]), ('trio', TRIO), ('all', None)]:
            rr, kk = r.p(patched(D, C, cols)), r.p(patched(C, D, cols))
            out['R_'+name], out['K_'+name] = rr-pd, pc-kk
            out['H_'+name] = (rr-pd + pc-kk) / 2
        alloc, e = allocation(r, C, D, pc, pd, rr, kk)
        out.update(alloc)
        direct_edge(r, a25, C, D, out, directions)
        mid = layer1((C.x + D.x) / 2)
        pm = r.p(mid.z)
        out['T_half'] = pc - pm
        out['R_half'] = r.p(patched(mid, C, [64])) - pm
        out['K_half'] = pc - r.p(patched(C, mid, [64]))
        out['H_half'] = (out['R_half'] + out['K_half']) / 2
    return r, out, e


def measure(name, pages):
    _, n, first, temp, _ = FILES[name]
    which = (pages[:, :-1] == ting).any(1).nonzero().flatten()
    log(f'\n=== {name} | temperature={temp} | {n} stock poems | {len(which)} poems with eligible 聽 ===')
    progress(f'{name} path patch: {len(which)} eligible poems')
    parts, directions, error = [], torch.zeros(width, dtype=F), 0.
    for step, idx in enumerate(which.split(BATCH)):
        ids = pages[idx, :-1]
        r, out, e = score_events(ids, temp, name=='main', directions)
        pid = idx[r.b]
        is_first = r.at((ids==ting).cumsum(1)) == 1
        data = dict(pid=pid, t=r.t, first=is_first, wrote=(pages[pid, r.t+1]==jian).double(), **out)
        parts.append(data)
        error = max(e, error)
        if step and step % 60 == 0:
            progress(f'{name}: processed {step*BATCH} eligible poems')
    tab = {k: torch.cat([b[k] for b in parts]) for k in parts[0]}
    num = len(tab['t'])
    check(num == int((pages[:, :-1]==ting).sum()) and int(tab['first'].sum()) == len(which), 'coverage')
    check(all(bool(torch.isfinite(v).all()) for v in tab.values()), 'finite table')
    log(f'eligible 聽={num} across {len(which)} poems, observed 聽見={int(tab["wrote"].sum())}, empirical share={float(tab["wrote"].mean()):.6f}')
    if name == 'main':
        log(f'max errors full MLP patch / three-way Shapley accounting {error:.3e}; receiver split, preactivation and direct control identities PASS (<1e-9)')
    # Preserve numerical event records, no raw text. pid below is zero-based.
    path = RUN / f'{name}-events.tsv.gz'
    with path.open('wb') as f, gzip.GzipFile(filename='', mode='wb', fileobj=f, mtime=0) as gz:
        gz.write(('seed\t'+'\t'.join(tab)+'\n').encode())
        for row in zip(*[col.tolist() for col in tab.values()]):
            gz.write((str(first+row[0])+'\t'+'\t'.join(map(str, row))+'\n').encode())
    log(path.name, 'sha256', digest(path))
    return tab, directions/num


def bootstrap(tab, n, seed):
    """Cluster bootstrap: sum each column per poem, including zero-hit poems.
    One set of equal-size index resamples feeds all contrasts, strata, ratios.
    Row zero of each returned vector is the estimate using the full sample.
    """
    arr = {'n': torch.ones_like(tab['C'])}
    arr.update({k:v for k,v in tab.items() if k not in ('t','pid','first')})
    for mask, label in [(tab['first'], 'first'), (~tab['first'], 'later')]:
        for k in ['n','C','T','U','R','K','H']:
            arr[label+'_'+k] = arr[k]*mask
    per = torch.zeros(n, len(arr), dtype=F)
    per.index_add_(0, tab['pid'], torch.stack(list(arr.values()), 1))
    g = torch.Generator().manual_seed(seed)
    sums = [per.sum(0, keepdim=True)]
    for sz in range(0, BOOTS, 80):
        b = min(80, BOOTS-sz)
        sample = torch.randint(n, (b, n), generator=g)
        weights = torch.zeros(b, n, dtype=F).scatter_add_(1, sample, torch.ones(b,n,dtype=F))
        sums.append(weights @ per)
    totals = dict(zip(arr,torch.cat(sums).T))
    res = {}
    for k, v in totals.items():
        base = k.split('_')[0]
        den = base+'_n' if base in ('first','later') else 'n'
        res[k] = v if k==den else v/totals[den]
    check(all(bool(torch.isfinite(v).all()) for v in res.values()), 'finite bootstrap')
    log(f'paired whole-poem bootstrap={BOOTS} seed={seed} N={n} 95% percentile intervals; occurrence-weighted means (not odds)')
    return res


def interval(v):
    return v[1:].quantile(torch.tensor([0.025,0.975],dtype=F)).tolist()


def fmt(v, digits=6, signed=True):
    spec = ('+' if signed else '') + f'.{digits}f'
    pt, lo, hi = [format(a, spec) for a in (float(v[0]), *interval(v))]
    return f'{pt} [{lo}, {hi}]'


def line(k, val, denom=None, sign=True):
    text = f'{k:24s} {fmt(val, signed=sign)}'
    if denom is not None:
        text += '    share % ' + fmt(100*val/denom, 3)
    log(text)


def summary(name, tab):
    main = name=='main'
    z = bootstrap(tab, FILES[name][1], 79025 if main else 79026)
    T, U, R, K, H = (z[k] for k in ('T','U','R','K','H'))
    log('\nC=intact, D=n25 off, off64=n64 off, D_with_C64=rescue, C_with_D64=targeted path cut')
    for k in ['C','D','off64','D_with_C64','C_with_D64'] + (['D_off64'] if main else []):
        line(k, z[k], sign=False)
    log('T=C-D, U=C-off64, R=D_with_C64-D, K=C-C_with_D64, H=(R+K)/2, bypass=T-H. Shares relative to T.')
    line('T', T)
    line('U', U)
    if main:
        line('U_dirty', z['U_dirty'])
    for k in ['R','K','H','bypass']:
        line(k,z[k],T)
    line('H / receiver U', H, U)
    line('K minus R', K-R)
    log('percentage points (not percent of T):')
    for k in ['T','U','R','K','H','bypass']:
        log(k, fmt(100*z[k], 4), 'pp')
    log('activation means and on/direction fractions at 聽; up/down and H sign use 1e-12 dead band')
    for k in ['a25','on25','a64C','a64D','a64diff','on64C','on64D','up64','down64','H_pos','H_neg','H_abs']:
        line(k,z[k],sign=k=='a64diff')
    line('activation shift rel %',100*z['a64diff']/z['a64C'])
    log('first vs later 聽 (receiver patch at all positions):')
    for label in ('first','later'):
        log(label, 'n', int(z[label+'_n'][0]))
        for k in ['C','T','U','R','K','H']:
            line(label+'_'+k,z[label+'_'+k],z[label+'_T'] if k in ('R','K','H') else None, k!='C')
    if not main:
        log('Robustness only; no second vote on verdict.')
        return
    log('\n=== Registered verdict | primary only ===')
    line('10% of T', 0.10*T)
    line('R - 0.10 T', R-0.10*T)
    line('K - 0.10 T', K-0.10*T)
    rt, kt = interval(R-0.10*T), interval(K-0.10*T)
    t, u = interval(T), interval(U)
    solitary = min(t[0], u[0])>0.020
    substantial = min(rt[0],kt[0])>0
    verdict = ('SUPPORTED' if solitary and substantial else 'REFUTED' if
               ((max(rt[1],kt[1])<0 and t[0]>0.020) or min(t[1],u[1])<0.020) else 'PARTIALLY / UNRESOLVED')
    direction = ('positive relay' if min(interval(R)[0],interval(K)[0])>0 else 'opposition' if
                 max(interval(R)[1],interval(K)[1])<0 else 'sign unresolved')
    log('Both standalone lower bounds > 0.020:', solitary, '| both path-minus-bar lower bounds positive:', substantial)
    log('D79 material two-step circuit:',verdict,'| direction:',direction)
    log('Detectability on D: full n64 removal / bar', fmt(z['U_dirty']/(0.10*T), 3), 'times')
    log('Interval widths R, K vs 10% point bar:', f'{interval(R)[1]-interval(R)[0]:.6f}', f'{interval(K)[1]-interval(K)[0]:.6f}', f'{float(0.1*T[0]):.6f}')
    log('\n=== Routes (secondary) ===')
    log('Shares of T. Other L1 receivers, joint trio (64/51/117), and joint all 128; no sums of single effects.')
    for suffix in ['51','117','trio','all']:
        for kind in ['R','K','H']:
            key = kind+'_'+suffix
            line(key, z[key], T)
    log('Current n64 activation alone, then remainder through previous positions (pointer keys)')
    for k in ['R_now','K_now','H_now','H_prev_keys']:
        line(k,z[k],T)
    log('Input to n64, target effect K on clean host. Both orders averaged for *_split. Shares of T.')
    for k in ['K_direct_only','K_heads_only','K_direct_split','K_heads_split']:
        line(k,z[k],T)
    log('Direct effect at n64 at 聽. Clean minus direct cut. Pre-ReLU: raw numerator at fixed clean RMS, then RMS change; then actual ReLU.')
    for k in ['pre_projection','pre_RMS','pre_direct','act_direct']:
        line(k,z[k])
    log('Three-factor output Shapley, contributions to T (clean vs dirty trajectories), allocated over 6 orders:')
    for k in ['phi_residual','phi_attention','phi_MLP']:
        line(k,z[k],T)
    line('phi_residual - phi_MLP',z['phi_residual']-z['phi_MLP'])
    log('n25 at half strength vs clean, n64 exchanged between these runs, shares relative to T_half')
    for k in ['T_half','R_half','K_half','H_half']:
        line(k,z[k],None if k=='T_half' else z['T_half'])
    progress('main estimates and bootstrap complete')


def rank_info(v, idx):
    rank = int((v>v[idx]).sum())+1
    arank = int((v.abs()>v[idx].abs()).sum())+1
    return rank, arank


def controls(pages, directions):
    log('\n=== Direct matched directions | all main 聽 ===')
    log('Effect on n64 activation (clean minus matched subtraction), attention fixed clean. Real n25 vs the 127 other L0 learned output directions at same length and firing.')
    d = directions
    rn, ra = rank_info(d,25)
    rest = d[torch.arange(width)!=25]
    log(f'n25 effect {float(d[25]):+.6f} signed rank {rn}/128, magnitude rank {ra}/128')
    log('127 controls 2.5%, 50%, 97.5%:', ' '.join(f'{float(v):+.6f}' for v in rest.quantile(torch.tensor([0.025,0.5,0.975],dtype=F))))
    log('direct read64 dot write25', f'{float(read64 @ O0[25]):+.6f}', 'cosine',f'{float((read64 @ O0[25])/(read64.norm()*O0[25].norm())):+.6f}')
    log('\n=== All 128 L1 recipients, first 400 eligible main poems (not D32) ===')
    ids = pages[:, :-1]
    few = ids[(ids==ting).any(1)][:400]
    total = torch.zeros(width,2,dtype=F)
    n, t = 0, 0.
    for batch in few.split(BATCH):
        r = Readout(batch, 0.85)
        a, C, D = pair(batch)
        pc,pd = r.p(C.z),r.p(D.z)
        t += float((pc-pd).sum())
        n += len(pc)
        for j in range(width):
            total[j,0] += (r.p(patched(D,C,[j]))-pd).sum()
            total[j,1] += (pc-r.p(patched(C,D,[j]))).sum()
    total /= n
    hv = total.mean(1)
    log(f'{n} steps, T={t/n:+.6f} bar={0.10*t/n:+.6f}, number with both mean R,K above bar={int((total.min(1).values>0.1*t/n).sum())}')
    log('signed and magnitude ranks are descriptive; H=average(R,K). Direct sender control column indexed by L0 number, not another receiver effect.')
    log('L1 recv   R            K            H            signed  magnitude    H/T %    | L0 same-number matched direct effect on n64')
    for j in hv.argsort(descending=True).tolist():
        rn, ra = rank_info(hv,j)
        log(f'n{j:<3} {float(total[j,0]):+.8f}  {float(total[j,1]):+.8f}  {float(hv[j]):+.8f}  {rn:3d}/128  {ra:3d}/128  {float(hv[j])*100*n/t:+.3f}   | n{j} {float(d[j]):+.8f}')
    progress('receiver sweep complete')


def contexts(pages):
    log('\n=== Exploratory context control | first 2000 main poems, all steps ===')
    out = torch.zeros(V, 8, dtype=F)
    for ids in pages[:2000, :-1].split(BATCH):
        r = Readout(ids, 0.85, everywhere=True)
        a, C, D = pair(ids)
        pc,pd = r.p(C.z),r.p(D.z)
        off = r.p(silence64(C))
        pr,pk = r.p(patched(D,C,[64])),r.p(patched(C,D,[64]))
        scores = torch.stack([torch.ones_like(pc),pc,pc-pd,pc-off,pr-pd,pc-pk,r.at(a),r.at(C.a[...,64]-D.a[...,64])],1)
        out.index_add_(0,ids.flatten(),scores)
    check(int(out[:,0].sum())==2000*80, 'context coverage')
    for label, v in [('聽',out[ting]),('夢',out[dream]),('not 聽',out.sum(0)-out[ting]),('neither 聽 nor 夢',out.sum(0)-out[ting]-out[dream])]:
        if not v[0]:
            log(label, 'no events')
            continue
        pc,t,u,rr,kk,a,da = (v[1:]/v[0]).tolist()
        h = (rr+kk)/2
        log(f'{label}: n={int(v[0])} P(見)={pc:.9f} T={t:+.9f} U={u:+.9f} R={rr:+.9f} K={kk:+.9f} H={h:+.9f} H/P={100*h/pc:+.4f}% mean n25={a:.6f} n64 difference={da:+.6f}')
    progress('context check complete')


def main():
    setup()
    anchor, pages, warm = [corpus(k) for k in FILES]
    anchor_test(anchor)
    table, directions = measure('main', pages)
    summary('main', table)
    other, _ = measure('warm',warm)
    summary('warm',other)
    controls(pages, directions)
    contexts(pages)
    ritual = poem(m, 20261225)
    (RUN/'poem.txt').write_text(ritual+'\n',encoding='utf8')
    log('Stock ritual poem seed 20261225 | poem.txt | sha256',digest(RUN/'poem.txt'))
    post = digest(WEIGHTS)
    log('model.safetensors sha256 end', post)
    check(post == SHA,'weights changed')
    log('Weights unchanged: True | CHECKS ALL PASS | D79 COMPLETE')
    progress('done')


if __name__ == '__main__':
    with (RUN/'output.txt').open('w',encoding='utf8',buffering=1) as report:
        main()
