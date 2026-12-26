"""D86. Run from this directory, via the campaign's dpy analyze.py.
All representations are ephemeral. Only text receipts and per-poem statistics leave RAM.
"""
import sys
sys.dont_write_bytecode = True
import os
from pathlib import Path
HERE = Path(__file__).resolve().parent
assert HERE == Path.cwd()
os.environ['TMPDIR'] = str(HERE)
os.environ['XDG_CACHE_HOME'] = str(HERE)
import hashlib
import math
import time
import gzip
import traceback
import json
from collections import Counter
from array import array
from datetime import datetime

sys.path.insert(0, str(HERE.parent.parent / 'tools'))
import torch
from common import load, WDIR, ROOT, Daughter
from daughter import rms_norm
from safetensors import safe_open

WEIGHT = Path(WDIR) / 'model.safetensors'
EXPECTED = '7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
PREREG = 'a4e33f671cf31efbc3abab1c314c0a379298d60a82c204458a325e65a4611448'
F32, F64 = torch.float32, torch.float64
N, M, DIAG, L, V, B, REPS = 4096, 2048, 256, 80, 384, 64, 2000
TEMP, SEED = 0.85, 86000000
TEST = ('F32', 'F16', 'T8', 'G8', 'H8', 'T4', 'T8m', 'G8m', 'H8m')
ALL = ('stock',) + TEST
T0 = time.monotonic()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def say(*s):
    print(*s, file=OUT, flush=True)


def stage(s):
    line = f'[{time.monotonic()-T0:.2f}s] {s}'
    print(line, flush=True)
    say(line)


def gate(s, x):
    say('GATE', 'PASS' if x else 'FAIL', s)
    if not x:
        raise AssertionError(s)


def cast_one(w, name, k):
    """Actually pack a fresh copy and unpack to float32. Byte counts refer to payload."""
    z = w.float()
    if name.endswith('m'):
        if k.startswith('position.'):
            z = z.tril()
        name = name[:-1]
    if name in ('F32', 'F16') or (name == 'H8' and k == 'bias'):
        packed = z.half() if name == 'F16' else z.clone()
        return packed.float(), packed.numel() * packed.element_size(), 0, str(packed.dtype)
    block = 32 if name in ('G8', 'H8') else z.numel()
    assert z.ndim == 2 and (block != 32 or z.shape[1] % block == 0)
    x = z.reshape(-1, block)
    qmax = 7 if name == 'T4' else 127
    scales = x.abs().amax(1, keepdim=True) / qmax
    scales[scales == 0] = 1.
    codes = (x / scales).round().clamp(-qmax, qmax).to(torch.int8)
    assert int(codes.min()) >= -qmax and int(codes.max()) <= qmax and scales.dtype == F32
    decoded = (codes.float() * scales).view_as(z)
    assert ((decoded.reshape_as(x)-x).abs() <= scales * 0.5001).all()
    n = codes.numel() // (2 if name == 'T4' else 1)
    return decoded, n, 4 * scales.numel(), 'int4_sim' if name == 'T4' else 'int8'


def make_models(stock, cfg):
    assert all(w.dtype == F64 and w.device.type == 'cpu' for w in stock.W.values())
    assert all(torch.isfinite(w).all() for w in stock.W.values())
    rows = stock.W['bias']
    gate('bias rows exactly identical; lossless deduplication possible', torch.equal(rows, rows[:1].expand_as(rows)))
    n = sum(w.numel() for w in stock.W.values())
    say(f'stock reader=float64 file_tensors={len(stock.W)} scalars={n} bias_shape={list(rows.shape)}')
    models = {'stock': stock}
    positions = [k for k in stock.W if k.startswith('position.')]
    clear = {k:(w.tril() if k in positions else w) for k,w in stock.W.items()}
    control = Daughter(clear,cfg,dtype=F64)
    row_ids = torch.arange(V).reshape(-1,stock.c['period'])
    before = stock.forward(row_ids)
    after = control.forward(row_ids)
    gate(f'clearing strict future entries at float64: {row_ids.size(0)} full {row_ids.size(1)}-step windows; max abs diff={float((before-after).abs().max()):.10g}', torch.equal(before,after))
    for k in positions:
        w = stock.W[k]
        usable = torch.ones_like(w,dtype=torch.bool).tril()
        gate(f'{k} future sentinel=-100000 count={int((~usable).sum())} live_count={int(usable.sum())} max_abs_live={float(w[usable].abs().max()):.9g} T8_scale={float(w.float().abs().max()/127):.9g}', (w[~usable]==-100000).all())
    say('Deviation 2026-12-25: initial F16 range gate stopped before generation; -inf only in future entries; all error norms below on live cells. Secondary suffix m clears only strict future position entries before scale estimation; explicit causal mask retained.')
    payload = {}
    for name in TEST:
        unpacked = {}
        b = s = 0
        types = Counter()
        delta = []
        erased = nlivepos = overflow = 0
        for k, w in stock.W.items():
            z, size, sb, label = cast_one(w, name, k)
            assert z.dtype == F32 and z.shape == w.shape
            if k in positions:
                if name=='F16':
                    assert torch.equal(z.isneginf(),~usable)
                    overflow += int(z.isneginf().sum())
                else:
                    assert torch.isfinite(z).all()
                nlivepos += int((w[usable]!=0).sum())
                erased += int(((z[usable]==0)&(w[usable]!=0)).sum())
                err = z[usable].double()-w[usable]
            else:
                err = z.double()-w
            assert torch.isfinite(err).all()
            delta.append(err.flatten())
            unpacked[k] = z
            b += size
            s += sb
            types[label] += 1
            if k == 'bias':
                r, br, sr, _ = cast_one(w[:1], name, k)
                assert torch.equal(z, r.expand_as(z))
                saved = size + sb - br - sr
                biasbytes = br + sr
                biasmax = float(err.abs().max())
        models[name] = Daughter(unpacked, cfg, dtype=F32)
        d = torch.cat(delta)
        assert name == 'F32' or bool((d != 0).any())
        payload[name] = (b+s, b+s-saved)
        say(f'PACK {name} formats={dict(types)} data_bytes={b} scale_bytes={s} dense_bytes={b+s} one_bias_row_bytes={biasbytes} dedup_bytes={b+s-saved} changed_live={int((d!=0).sum())}/{d.numel()} rms_error={float(d.square().mean().sqrt()):.10g} max_error={float(d.abs().max()):.10g} bias_max={biasmax:.10g}')
        say(f'MASK {name} future_negative_infinities={overflow} nonzero_live_position_cells_rounded_to_zero={erased}/{nlivepos} erased_percent={100*erased/nlivepos:.5f}%')
    for a in TEST:
        say(f'SIZE {a} fraction_dense_vs_F32={payload[a][0]/payload["F32"][0]:.6f} fraction_dedup_vs_F32={payload[a][1]/payload["F32"][1]:.6f}')
    say(f'H8_minus_G8_dedup_bytes={payload["H8"][1]-payload["G8"][1]}')
    for a in ('T8','G8','H8'):
        diff=[k for k in stock.W if not torch.equal(models[a].W[k],models[a+'m'].W[k])]
        gate(a+'m changes position tensors only; same payload',diff==positions and payload[a]==payload[a+'m'])
    gate('finite usable weights, int codes in range, half-step bound, same full tensors except stored bias in H8 vs G8',
         [k for k in stock.W if not torch.equal(models['G8'].W[k], models['H8'].W[k])] == ['bias'])
    return models


def sampler(lp):
    # Out of place, to preserve raw reader scores for the gate. Draw in the reader's native arithmetic.
    v = lp / TEMP
    v[..., 1] = -torch.inf
    return v.softmax(-1).double()


def noise(start, size):
    e = torch.empty(size, L, V, dtype=F64)
    for i in range(size):
        e[i].exponential_(1., generator=torch.Generator().manual_seed(SEED + start + i))
    assert torch.isfinite(e).all() and (e>0).all()
    return e


def compose(m, e, check):
    """KV analogue of daughter.py, related to D47. D70 exponential race for paired draws."""
    w, size, dt = m.W, e.shape[0], m.embed.dtype
    width, nh, nl = (m.c[k] for k in ('width', 'heads', 'layers'))
    half = width//2
    names = [f'layers.{l}.heads.{i}' for l in range(nl) for i in range(nh)]
    keys = {k: torch.empty(size, L, width, dtype=dt) for k in names + ['pointer']}
    vals = {k: torch.empty_like(keys[k]) for k in names}
    prev = {k: torch.zeros(size, half, dtype=dt) for k in keys}
    ids = torch.full((size, L+1), m.id['~'], dtype=torch.long)
    raws = []

    def score(h, k, i, j):
        q = h @ w[k+'.q'].T
        f = h @ w[k+'.k'].T
        keys[k][:,j,:half] = prev[k]
        keys[k][:,j,half:] = f[:,half:]
        prev[k] = f[:,:half]
        return (torch.bmm(keys[k][:,:j+1], q.unsqueeze(-1)).squeeze(-1) / math.sqrt(width)
                + w[f'position.{i}'][j,:j+1])

    for j in range(L):
        x = m.embed[ids[:,j]]
        for l in range(nl):
            h, update = rms_norm(x), 0
            for i in range(nh):
                k = f'layers.{l}.heads.{i}'
                a = score(h, k, i, j).softmax(-1)
                vals[k][:,j] = h @ w[k+'.v'].T
                update = update + torch.bmm(a.unsqueeze(1), vals[k][:,:j+1]).squeeze(1) @ w[k+'.o'].T
            x = x + update
            x = x + (rms_norm(x) @ w[f'layers.{l}.first'].T).relu() @ w[f'layers.{l}.second'].T
        h = rms_norm(x)
        logits = h @ m.unembed.T + w['bias'][j]
        mix = torch.cat((logits, score(h, 'pointer', nh, j)), dim=-1).softmax(-1)
        lp = mix[:,:V].scatter_add(1, ids[:,:j+1], mix[:,V:]).log()
        if check:
            raws.append(lp)
        ids[:,j+1] = (sampler(lp) / e[:,j]).argmax(-1)
    if check:
        direct = m.forward(ids[:,:-1])
        gap = float((direct-torch.stack(raws, dim=1)).abs().max())
        nbad = int(((sampler(direct)/e).argmax(-1)!=ids[:,1:]).sum())
        return ids, gap, nbad
    return ids


def generate(models):
    stage('free generation; validating first batch against daughter.py')
    pages = {name: torch.empty(N,L+1,dtype=torch.long) for name in ALL}
    for i in range(0,N,B):
        e = noise(i,B)
        for name, model in models.items():
            result = compose(model, e, i == 0)
            if i == 0:
                ids, gap, nbad = result
                gate(f'{name} first_batch={B} positions={B*L} forward_max_abs_logP={gap:.9g} direct_race_mismatches={nbad}',
                     gap < (1e-10 if name == 'stock' else 1e-4) and nbad == 0)
                if name == 'stock':
                    pick = range(0,B,8)
                    ok = sum(model.decode(ids[j].tolist()) == model.generate('~', L, temperature=TEMP, seed=SEED+j) for j in pick)
                    gate(f'stock generate() exact poems {ok}/{len(pick)} double races', ok == len(pick))
            else:
                ids = result
            pages[name][i:i+B] = ids
        if (i+B)%1024 == 0:
            stage(f'wrote {i+B} / {N} per arm')
    for name, p in pages.items():
        gate(f'{name} no generated ＊; page SHA256=' + hashlib.sha256(array('H',p.flatten().tolist()).tobytes()).hexdigest(),
             (p[:,0]==0).all() and (p!=1).all() and p.min()>=0 and p.max()<V)
    return pages


def law(model, ids, last=False):
    # The reference and all arms are measured by the unmodified library reader, not our KV implementation.
    c = {}
    lp = model.forward(ids, c)
    cp = c['copy'].double().sum(-1)
    if last:
        lp, cp = lp[:,-1:], cp[:,-1:]
    z = sampler(lp)
    assert torch.isfinite(z).all() and torch.isfinite(cp).all() and not z[...,1].any()
    z /= z.sum(-1,keepdim=True)
    return z, cp


def distances(p, q):
    # Masked id has p=q=0. Zero its contribution by giving its denominator value 1.
    # Generalized KL form avoids cancellation when drift is at fp32 rounding scale.
    d = p-q
    tv = d.abs().sum(-1)*0.5
    denom = q.clone()
    denom[...,1] = 1.
    assert (denom > 0).all()
    kl = (p*(d/denom).log1p()-d).sum(-1)
    assert torch.isfinite(kl).all() and kl.min()>=-1e-17
    return tv, kl


def measure(models, pages):
    stage('A. shared stock prefixes: unmodified forward and copy cache')
    stats = {a: [] for a in TEST}
    acct = {a: torch.zeros(4,dtype=F64) for a in ALL}
    tvs = {a: [] for a in TEST}
    idc = models['stock'].id
    for i in range(0,M,B):
        x = pages['stock'][i:i+B,:L]
        p, cp = law(models['stock'], x)
        if not i:
            tv,kl = distances(p,p)
            gate(f'self distance maxTV={tv.max():.8g} maxKL={kl.max():.8g}', not tv.any() and not kl.any())
        end, love = x==idc['。'], x==idc['愛']
        ptop = p.argmax(-1)
        for a in ALL:
            q, cq = (p,cp) if a=='stock' else law(models[a], x)
            acct[a] += torch.stack((end.sum(), q[...,idc['~']][end].sum(), love.sum(), q[...,idc['你']][love].sum()))
            if a == 'stock':
                continue
            tv,kl = distances(p,q)
            flips = (q.argmax(-1)!=ptop).sum(-1)
            tvs[a].append(tv.flatten())
            stats[a].append(torch.stack([tv.mean(-1),kl.sum(-1),flips,(cq-cp).mean(-1),(cq-cp).abs().mean(-1)],1))
    for a in ALL:
        ne, ep, nl, lp = acct[a].tolist()
        say(f'FIXED {a} end_steps={int(ne)} P(~|。)={ep/ne:.9f} love_steps={int(nl)} P(你|愛)={lp/nl:.9f}')
        if a=='stock':
            continue
        stats[a] = torch.cat(stats[a])
        tv = torch.cat(tvs[a])
        r = stats[a].mean(0)
        tail = float(torch.quantile(tv,0.99))
        say(f'TAIL {a} p99_TV={tail:.10g} max_TV={tv.max():.10g} top_flips={int(stats[a][:,2].sum())}/{tv.numel()} top_agreement={100*(1-r[2]/L):.5f}% mean_copy_delta={r[3]:+.10g} mean_abs_copy_delta={r[4]:.10g} KL_nats_per_step={r[1]/L:.10g}')
    gate('all same-page native sampler probabilities finite, positive on common support and ＊ blocked', True)
    return stats


def habits(pages, idc):
    out = {}
    for a, page in pages.items():
        x = page[:,1:]
        left, right = x[:,:-1], x[:,1:]
        pairs = (left * V + right).sort(-1).values
        distinct = 1 + (pairs[:,1:]!=pairs[:,:-1]).sum(-1)
        ani = ((left==idc['愛']) & (right==idc['你'])).sum(-1)
        marks = (x==idc['~']).sum(-1)
        eligible = left==idc['。']
        closes = (eligible & (right==idc['~'])).sum(-1)
        out[a] = torch.stack((distinct,ani,marks,closes,eligible.sum(-1)), dim=-1).double()
        eq = x==pages['stock'][:,1:]
        prefix = eq.long().cumprod(1).sum(-1)
        ok = int((prefix==L).sum())
        say(f'REPLAY {a} exact={ok}/{N} pct={100*ok/N:.4f}% same_first_20={int((prefix>=20).sum())}/{N} mean_common_prefix={prefix.double().mean():.4f} aligned_character_match={eq.double().mean():.6f}')
        out[a] = torch.cat([out[a],prefix[:,None]],dim=1)
        v = behavior(out[a].mean(0))
        say(f'HABITS {a} distinct={v[0]:.8f} 愛你={v[1]:.8f} marks={v[2]:.8f} closure={v[3]:.8f} closed={int(closes.sum())}/{int(eligible.sum())}')
    return out


def behavior(t):
    return torch.stack([t[...,0]/(L-1), t[...,1], t[...,2], t[...,3]/t[...,4]],dim=-1)


def receipt(A, H):
    # Sufficient statistics for independent paired interval calculations; no model or sampled text.
    with gzip.open('poem_stats.tsv.gz','wt',encoding='utf8') as f:
        print('seed\tarm\tdistinct_count\t愛你\tmarks\tcloses\teligible\treplay_prefix\tmean_tv\tseq_kl\tflips\tcopy_shift\tabs_copy_shift',file=f)
        for name in ALL:
            a = A[name].tolist() if name in A else []
            for i,h in enumerate(H[name].tolist()):
                print(SEED+i, name, *map(int,h), *(a[i] if i<len(a) else ['']*5), sep='\t', file=f)
    say('poem_stats.tsv.gz sha256='+sha('poem_stats.tsv.gz'))


def resampled_means(x,seed):
    n = x.shape[0]
    g = torch.Generator().manual_seed(seed)
    result = []
    # One vector of resampling counts per replicate; shared across all paired columns.
    for start in range(0,REPS,100):
        nr = min(100, REPS-start)
        ind = torch.randint(n,(nr,n),generator=g)
        count = torch.zeros(nr,n,dtype=F64).scatter_add_(1,ind,torch.ones(nr,n,dtype=F64))
        result.append((count @ x.flatten(1) / n).reshape(nr,*x.shape[1:]))
    return torch.cat(result)


def status(Ls):
    return 'FAIL' if 'FAIL' in Ls else 'UNRESOLVED' if 'UNRESOLVED' in Ls else 'PASS'


def endpoint(name, label, val, ci, limit, signed):
    low = -limit if signed else -math.inf
    lo,hi = ci.tolist()
    s = 'PASS' if lo>=low and hi<=limit else 'FAIL' if hi<low or lo>limit else 'UNRESOLVED'
    fmt = '+.9g' if signed else '.9g'
    say(f'{label} {name} {val:{fmt}} [{lo:{fmt}}, {hi:{fmt}}] margin={limit:.3f} {s}')
    return s


def verdict(A,H):
    stage('paired poem bootstrap; pointwise 95% percentile intervals')
    law_data = torch.stack([A[a][:,:2] for a in TEST],dim=1)
    law_mean = law_data.mean(0)
    quant = torch.tensor([0.025,0.975],dtype=F64)
    law_ci = torch.quantile(resampled_means(law_data,860001),quant,dim=0)
    free_data = torch.stack([H[a][:,:5] for a in ALL],dim=1)
    free = behavior(free_data.mean(0))
    free_mean = free[1:] - free[:1]
    boot = behavior(resampled_means(free_data,860002))
    free_ci = torch.quantile(boot[:,1:]-boot[:,:1],quant,dim=0)
    result = {}
    for i,a in enumerate(TEST):
        law_stat = [endpoint(a, label, law_mean[i,j], law_ci[:,i,j], lim, False)
                    for j,(label,lim) in enumerate([('A.mean_TV',0.010),('A.seq_KL',0.020)])]
        habit_stat = [endpoint(a, label, free_mean[i,j], free_ci[:,i,j], lim, True)
                      for j,(label,lim) in enumerate([('B.distinct',0.015),('B.愛你',0.10),('B.marks',0.20),('B.closure',0.015)])]
        seq = law_mean[i,1]
        say(f'LAW {a} mean_TV_percent={100*law_mean[i,0]:.7f}% mean_TV_pp={100*law_mean[i,0]:.7f} seq_KL_nats={seq:.10g} Pinsker_plugin={math.sqrt(seq/2):.8g} Pinsker_plugin_CI_high={math.sqrt(law_ci[1,i,1]/2):.8g}')
        overall = status(law_stat + habit_stat)
        outcome = {'PASS':'SURVIVES','FAIL':'FAILS','UNRESOLVED':'UNRESOLVED'}[overall]
        result[a] = (status(law_stat), status(habit_stat), outcome)
        say(f'RESULT {a} law={result[a][0]} habits={result[a][1]} voice={outcome} passed={(law_stat+habit_stat).count("PASS")}/6')
    say('POWER T4 law', 'detected' if result['T4'][0]=='FAIL' else 'UNDERPOWERED; do not endorse a port',
        'habits', 'detected' if result['T4'][1]=='FAIL' else 'UNDERPOWERED')
    calls = [result['F32'][2],result['F16'][2],result['T8'][0]]
    expect,opposite = ['SURVIVES','SURVIVES','FAIL'],['FAILS','FAILS','PASS']
    label = ('UNRESOLVED' if 'UNRESOLVED' in calls or result['T4'][0]!='FAIL' else 'SUPPORTED' if calls==expect
             else 'REFUTED' if calls==opposite else 'PARTIALLY')
    say('D86 primary prediction', label, 'F32/F16 survival and T8 law failure:', *calls)
    say(f'RATIOS seq_KL T8_over_G8={law_mean[2,1]/law_mean[3,1]:.6f} G8_over_H8={law_mean[3,1]/law_mean[4,1]:.6f}')
    for a in ('T8','G8','H8'):
        ratio = law_mean[TEST.index(a+'m'),1]/law_mean[TEST.index(a),1]
        say(f'MASK_REPAIR {a} seq_KL_factor={1/ratio:.7g} seq_KL_drop={100*(1-ratio):.5f}%')


def family(k):
    if k in ('bias', 'descriptors'):
        return k
    if k.startswith(('pointer.', 'position.')):
        return k.split('.')[0]
    if k.startswith(('input.', 'output.')):
        return 'embeddings'
    if '.heads.' in k:
        return 'attention'
    assert k.endswith(('.first','.second'))
    return 'MLPs'


def diagnostics(models,cfg,refs):
    stage('explanatory only: storage in double; restore one family; alphabet stress')
    sample = refs[:DIAG,:L]
    stock = models['stock']
    p = torch.cat([law(stock,b)[0] for b in sample.split(B)])
    def compare(m):
        results = []
        for b,y in zip(sample.split(B), p.split(B)):
            tv,kl = distances(y,law(m,b)[0])
            results.append(torch.stack([tv.mean(-1),kl.sum(-1)],dim=-1))
        return torch.cat(results).mean(0).tolist()
    for name in TEST:
        dmodel = Daughter(models[name].W,cfg,dtype=F64)
        tv,kl = compare(dmodel)
        say(f'STORAGE64 {name} n={DIAG} mean_TV={tv:.10g} seq_KL={kl:.10g}')
    groups = Counter(family(k) for k in stock.W)
    say('restoration family tensor counts', dict(groups))
    for name in ('T8','G8','T8m','G8m'):
        base = models[name]
        tv0,kl0 = compare(base)
        say(f'RESTORE {name} none n={DIAG} mean_TV={tv0:.10g} seq_KL={kl0:.10g}')
        for fam in groups:
            w = {k:(models['F32'].W[k] if family(k)==fam else z) for k,z in base.W.items()}
            restored = Daughter(w,cfg,dtype=F32)
            tv,kl = compare(restored)
            say(f'RESTORE {name} {fam} mean_TV={tv:.10g} seq_KL={kl:.10g} KL_reduction={100*(1-kl/kl0):+.4f}%')
    alphabet = torch.stack([torch.zeros(V,dtype=torch.long),torch.arange(V)],dim=1)
    p = law(stock,alphabet,last=True)[0]
    for name in TEST:
        q = law(models[name],alphabet,last=True)[0]
        tv,kl=distances(p,q)
        j=int(tv.argmax())
        say(f'ALPHABET {name} n={V} mean_TV={tv.mean():.10g} max_TV={tv.max():.10g} worst={repr(stock.vocab[j])} top_flips={int((p.argmax(-1)!=q.argmax(-1)).sum())}/{V} mean_step_KL={kl.mean():.10g}')


@torch.inference_mode()
def main():
    stage('D86 small numbers | daughter-eim1 EIM-1 | 20261225-burn-D86 | ' + datetime.now().astimezone().isoformat())
    say('PREREG.md sha256=' + sha('PREREG.md'), 'registered prefix sha256=' + PREREG)
    head = Path('PREREG.md').read_bytes().split(b'## Deviations\n')[0]+b'## Deviations\n'
    gate('preregistration preserved', hashlib.sha256(head).hexdigest()==PREREG)
    gate('weights sha256 at start ' + sha(WEIGHT),sha(WEIGHT)==EXPECTED)
    for path in [Path('analyze.py'), Path(ROOT)/'daughter.py', Path(WDIR)/'config.json']:
        say(path.name, 'sha256='+sha(path))
    try:
        model=load(threads=1)
    except Exception as exc:
        say('blocked:',repr(exc))
        raise
    say('torch',torch.__version__,'device',model.embed.device,'threads',torch.get_num_threads(),'nice',os.nice(0))
    gate('CPU one thread, IDs and period',model.embed.device.type=='cpu' and torch.get_num_threads()==1 and model.id['~']==0 and model.id['＊']==1 and len(model.vocab)==V and model.c['period']>=L)
    with safe_open(str(WEIGHT),framework='pt',device='cpu') as f:
        say('original on-disk dtypes:',dict(Counter(str(f.get_tensor(k).dtype) for k in f.keys())))
    cfg=json.loads((Path(WDIR)/'config.json').read_text())
    say(f'starter=~ steps={L} adjacent_pairs={L-1} T={TEMP} unknown_mask=1 free_n={N} per_arm_chars={L*N} stock_prefix_poems={M} stock_steps={M*L} diagnostic_n={DIAG} seeds={SEED}..{SEED+N-1}')
    say('methods D70 double exponential races, incremental KV like D47. F32=float32 F16=float16 T8=int8 per tensor G8=int8 per row-block of 32 H8=G8 + float32 bias T4=simulated int4 per tensor. 127 or 7; float32 scales; float32 compute except stock and STORAGE64.')
    say(f'bootstrap reps={REPS} seeds A=860001 B=860002 95% pointwise CIs. TV<=0.010 (1%) and KL<=0.020 nats per poem (population Pinsker <=0.10 at margin). Free margins: 0.015 0.10 0.20 0.015.')
    models=make_models(model,cfg)
    pages=generate(models)
    H=habits(pages,model.id)
    A=measure(models,pages)
    receipt(A,H)
    verdict(A,H)
    diagnostics(models,cfg,pages['stock'])
    ritual=model.generate('~',L,temperature=TEMP,seed=20261225)
    Path('poem.txt').write_text(ritual,encoding='utf8')
    say('RITUAL stock seed=20261225 poem.txt sha256='+sha('poem.txt'),repr(ritual))
    gate('stock parameters unchanged in memory vs fresh load', all(torch.equal(model.W[k],w) for k,w in load(threads=1).W.items()))
    gate('weights sha256 at end '+sha(WEIGHT),sha(WEIGHT)==EXPECTED)
    gate('prereg unchanged at end '+sha('PREREG.md'),sha('PREREG.md')==PREREG_AT_START)
    stage('D86 run complete; integrity gates passed')


if __name__=='__main__':
    PREREG_AT_START=sha('PREREG.md')
    with open('output.txt','w',encoding='utf8') as OUT:
        try:
            main()
        except Exception:
            traceback.print_exc(file=OUT)
            say('interrupted, original weight sha256=',sha(WEIGHT))
            raise
