"""D07-repl. From this directory run: dispatcher/dpy analyze.py
Produces output.txt and raw ledgers; anchor.py is a local companion. No reference implementation imported except stock for sampling and validation.
"""
import sys
sys.dont_write_bytecode = True
from contextlib import redirect_stdout
from datetime import datetime
import os
import math
from time import monotonic
from pathlib import Path
import traceback
import torch as t
import anchor as a


class Log:
    def __init__(self, *sinks):
        self.sinks = sinks
    def write(self, text):
        for f in self.sinks:
            f.write(text)
        if '\n' in text:
            self.flush()
        return len(text)
    def flush(self):
        for f in self.sinks:
            f.flush()


def pr(x):
    # Trace/Frobenius ratio on unscaled scatter. Works with any leading dimensions.
    r = x.reshape(-1, x.size(-1))
    r = r - r.sum(0, keepdim=True) / len(r)
    c = r.T.mm(r)
    return c.trace().square() / c.square().sum()


def pr4(h):
    return t.stack([pr(v) for v in h])


def unit(x):
    return x * t.rsqrt(x.square().sum(-1, keepdim=True)/x.size(-1) + 1e-6)


def table(w, which):
    return w['descriptors'].T.mm(w[which+'.meaning'].T) + w[which+'.word'].T


class Page:
    """Independent batched calculator from tensor weights. Optional past by depth.

    In a branched pass each column is a different counterfactual endpoint. No
    counterfactual state can be read by the next column. Earlier keys/values
    always come from the natural donor, including the lagged half of the self key.
    """
    def __init__(self, weights):
        self.w = weights
        self.emb = table(weights, 'input')
        self.read = table(weights, 'output')
        p = self.emb.shape[1]
        self.mask = t.ones(p,p,dtype=t.bool).triu(diagonal=1)
        self.scale = math.sqrt(p)
        self.half = p // 2

    def scores(self, w, root, index, current, history):
        T = current.shape[1]
        q = current @ w[root+'.q'].T
        keymap = w[root+'.k']
        k = history @ keymap.T
        d = self.half
        # Split the dot product: first half one step late, second half local.
        raw = t.bmm(q[...,d:], k[...,d:].transpose(1,2))
        if T > 1:
            raw[:,:,1:] += t.bmm(q[...,:d], k[:,:-1,:d].transpose(1,2))
        if history is not current:
            correction = (current-history) @ keymap[d:].T
            raw.diagonal(dim1=1, dim2=2).add_((q[...,d:]*correction).sum(-1))
        raw.div_(self.scale).add_(w[f'position.{index}'][:T,:T])
        return raw.masked_fill_(self.mask[:T,:T], float('-inf'))

    def stack(self, ids, *, matrices=None, donor=None, wrong=False):
        w = self.w if matrices is None else matrices
        stream = [self.emb[ids]]
        natural_inputs = []
        for level in (0,1):
            h = unit(stream[-1])
            natural_inputs.append(h)
            previous = h if donor is None else donor[level]
            base = f'layers.{level}'
            update = t.zeros_like(h)
            for head in (0,1):
                root = base + '.heads.' + str(head)
                energy = self.scores(w, root, head ^ int(wrong), h, previous)
                attn = energy.softmax(2)
                # Pool normalized inputs then apply V and O (linear).
                pooled = t.bmm(attn, previous)
                if donor is not None:
                    weight = attn.diagonal(dim1=1,dim2=2).unsqueeze(-1)
                    pooled.addcmul_(weight,h-previous)
                update += (pooled @ w[root+'.v'].T) @ w[root+'.o'].T
            skip = stream[-1] + update
            positive = (unit(skip) @ w[base+'.first'].T).clamp_min_(0)
            stream.append(skip + positive @ w[base+'.second'].T)
        stream.append(unit(stream[-1]))
        return stream, natural_inputs

    def logp(self, ids, y):
        T = ids.shape[1]
        vocab = y @ self.read.T + self.w['bias'][:T]
        ptr = self.scores(self.w, 'pointer', 2, y, y)
        # One partition function across the two sources. No sampler mask.
        logz = t.logaddexp(t.logsumexp(vocab,2),t.logsumexp(ptr,2)).unsqueeze(-1)
        probs = t.exp(vocab-logz)
        probs.scatter_add_(2, ids.unsqueeze(1).expand(-1,T,-1), t.exp(ptr-logz))
        return probs.log()


def compare(m, reader, ids, h, lp):
    taps, gold = a.grab(m,ids)
    return t.tensor([a.peak(x-y) for x,y in zip(taps,h)] + [a.peak(lp-gold)],dtype=t.float64)


def nll(lp, target):
    return -lp[:,:-1].gather(2,target[:,1:,None]).mean()


def ci_of_mean(x, indices):
    sims = x[indices].mean(1)
    return t.quantile(sims, t.tensor([.025,.975],dtype=t.float64), dim=0)


def describe(x, ix):
    endpoints = ci_of_mean(x,ix)
    return f'{x.mean():.5f} [{endpoints[0]:.5f}, {endpoints[1]:.5f}]'


def branches(m, page, ids, natural, histories, lp, bi):
    pears, losses = [], []
    check_gap = 0.
    tested = 0
    for step in range(1,10):
        new = ids.roll(step, 0)
        branch, _ = page.stack(new, donor=histories)
        if bi == 0:
            for pos in [0,1,8,40,80]:
                # Batch of ten literal hybrid prefixes, one changed endpoint each.
                literal = ids[:, :pos+1].clone()
                literal[:,-1] = new[:,pos]
                ref = a.grab(m,literal)[0]
                check_gap = max(check_gap, *(a.peak(u[:,-1]-v[:,pos]) for u,v in zip(ref,branch)))
                tested += len(ids)
        pears.append(pr4(branch))
        losses.append(nll(lp,new))
    return t.stack(pears), t.stack(losses), check_gap, tested


def natural_and_broken(m,page,ids):
    print('\nREADER CHECK AND BRANCH CONSTRUCTION')
    probe_err = []
    for i,s in enumerate(a.CHECKS):
        token = t.tensor([m.encode(s)])
        layers, _ = page.stack(token)
        pred = page.logp(token,layers[-1])
        probe_err.append(compare(m,page,token,layers,pred))
        if i == 0:
            broken,_ = page.stack(token,wrong=True)
            off = a.peak(page.logp(token,broken[-1]) - m.forward(token))
    print('position swap max abs logP gap on fixed probe',f'{off:.9e}')
    print('fixed and 128 max gaps (input L0 L1 final logP)', ' '.join(f'{z:.3e}' for z in t.stack(probe_err).amax(0)))
    assert off > 1e-6 and float(t.stack(probe_err).max()) < 1e-8
    original, swapped, loss, altloss, errors, traces = [], [], [], [], [], []
    worst_branch, checks = 0.,0
    with open('blocks.tsv','w',encoding='utf-8') as ledger:
        print('first_seed\toffset\tinput\tL0\tL1\tfinal\tNLL_current',file=ledger)
        for bi,block in enumerate(ids.split(10)):
            h,hist = page.stack(block)
            lp = page.logp(block,h[-1])
            errors.append(compare(m,page,block,h,lp))
            traces.append(h)
            here = pr4(h)
            original.append(here)
            loss.append(nll(lp,block))
            rotated,rotloss,gap,n = branches(m,page,block,here,hist,lp,bi)
            worst_branch = max(worst_branch,gap)
            checks += n
            swapped.append(rotated)
            altloss.append(rotloss)
            for shift,(row,cost) in enumerate([(here,loss[-1])] + list(zip(rotated,rotloss))):
                print(a.FRESH_START+10*bi, shift, *(f'{v:.15g}' for v in row), f'{cost:.15g}',sep='\t',file=ledger)
    pos = t.stack(original)
    sh = t.stack(swapped)
    maxima = t.stack(errors).amax(0)
    print('fresh max abs gaps (input L0 L1 final logP)', ' '.join(f'{z:.3e}' for z in maxima))
    print('hybrid literal stock prefix checks', checks, 'positions 0 1 8 40 80; max abs state gap', f'{worst_branch:.3e}')
    inv = a.peak(pos[:,0,None]-sh[:,:,0])
    print('preserved input PR max abs gap', f'{inv:.3e}')
    assert checks == 450 and max(float(maxima.max()), worst_branch, inv) < 1e-8
    all_traces = [t.cat(xs) for xs in zip(*traces)]
    prgap = a.peak(a.sv_row(all_traces)-pr4(all_traces))
    print('pooled PR trace vs SVD max abs gap', f'{prgap:.3e}')
    assert prgap < 1e-8
    print('reader gates PASS')
    return pos, sh, t.stack(loss), t.stack(altloss), all_traces


def fresh_checks(m,page,ids,pos,all_traces,ix):
    print('\nFRESH: dictionary and frequency controls (R1)')
    pooled = pr4(all_traces)
    dictionary = pr(page.emb)
    tests = a.matrix_nulls(page.emb,ids,737103001,99,pr)
    nullavg = tests.mean(0)
    ratios = t.stack([dictionary, pooled[0]]) / nullavg
    types = ids.unique()
    equal = pr(page.emb[types])
    print(f'dictionary PR {dictionary:.5f}; matched direction nulls 99 seeds 737103001..737103099: dictionary / pooled input means',a.fvec(nullavg,5))
    print('null minima',a.fvec(tests.amin(0),5), 'maxima',a.fvec(tests.amax(0),5), 'real/null',a.fvec(ratios,5))
    print('pooled types',len(types),'of',len(page.emb),'equal-type PR', f'{equal:.5f}', 'frequency/equal',f'{pooled[0]/equal:.5f}')
    print('pooled input < half equal-type PR',bool(pooled[0] < .5*equal))
    print('pooled PR no 。 positions',a.fvec(pr4([x[ids!=m.id['。']] for x in all_traces]),5))
    print('pooled PR at all positions',a.fvec(pooled,5))
    cnt = t.bincount(ids.ravel(),minlength=384)
    print('most frequent', ', '.join(f'{m.vocab[j]!r} {int(cnt[j])} {cnt[j].item()/ids.numel():.2%}' for j in cnt.topk(6).indices))
    print('pooled adjusted within-character variance', ' / '.join(f'{a.within(x,ids):.2%}' for x in all_traces))
    single,_ = page.stack(t.arange(384)[:,None])
    print('pooled isolated PR', a.fvec(pr4([x[:,0][ids] for x in single]),5))
    iso = t.stack([pr4([x[:,0][piece] for x in single]) for piece in ids.split(10)])
    print('block means isolated', a.fvec(iso.mean(0),5), f'H3 {int(a.bars(iso)[1].sum())}/{len(pos)}')
    r1 = bool(30 <= dictionary <= 75 and (ratios < .90).all())
    print('R1 dictionary in 30..75 and both ratios <0.90:',r1)
    print('\nFRESH: depth and reproducibility (R2)')
    print('30 blocks × 10 poems; per block 810 states; pooled', ids.numel(), 'states per depth')
    mean = pos.mean(0)
    print('natural mean',a.fvec(mean,5),'min',a.fvec(pos.amin(0),5),'max',a.fvec(pos.amax(0),5))
    print('95% block bootstrap CI of natural means low',a.fvec(ci_of_mean(pos,ix)[0],5),'high',a.fvec(ci_of_mean(pos,ix)[1],5))
    print('ratios of means to input',a.fvec(mean[1:]/mean[0],5))
    dev = 100*(mean / t.tensor(a.OLD_MEANS,dtype=t.float64) - 1.)
    print('vs original block means (%)',a.fvec(dev,5),'maximum absolute',f'{dev.abs().max():.5f}%')
    h2,h3 = (int(x.sum()) for x in a.bars(pos))
    print(f'H2 (max <=32): {h2}/{len(pos)}; H3 (both post-block >=1.10 times input): {h3}/{len(pos)}')
    r2 = bool(min(h2,h3) >= 27 and (dev.abs() <= 10).all())
    print('R2 >=27/30 each, 10% mean tolerance:',r2)
    return r1,r2


def shuffled_test(page,ids,pos):
    print('\nFRESH: position and embedding fixed, permuted layer entries (R3)')
    print('99 stacks seeds 737104001..737104099; trained tested against each draw mean; plus-one p')
    big = []
    t0 = monotonic()
    with open('shuffles.tsv','w',encoding='utf-8') as out:
        print('seed\tblock_first_seed\tinput\tL0\tL1\tfinal',file=out)
        for j in range(99):
            seed = 737104001 + j
            matrices = a.scrambled(page.w,seed)
            prs = []
            for b,block in enumerate(ids.split(10)):
                states,_ = page.stack(block,matrices=matrices)
                line = pr4(states)
                prs.append(line)
                print(seed,a.FRESH_START+10*b, *(f'{v:.15g}' for v in line),sep='\t',file=out)
            big.append(t.stack(prs))
            if (j+1) % 10 == 0 or j==98:
                print(f'permuted stack {j+1}/99 ({monotonic()-t0:.1f} s)')
    per_block = t.stack(big)
    draws = per_block.mean(1)
    trained = pos.mean(0)
    assert a.peak(per_block[:,:,0] - pos[:,0]) < 1e-8
    wins = (draws[:,1:] >= trained[None,1:]).sum(0)
    p = (wins.double()+1)/(len(draws)+1)
    for i,label in enumerate(a.DEPTH[1:]):
        x = draws[:,i+1]
        print(f'{label} trained {trained[i+1]:.5f}; control mean {x.mean():.5f} min {x.min():.5f} max {x.max():.5f}; >=trained {int(wins[i])}/99 p={p[i]:.2f}')
    rates = (per_block[:,:,1:3]/per_block[:,:,:1]).mean(1)
    stack_pass = (rates >= 1.10).all(1)
    block_pass = a.bars(per_block)[1]
    print(f'shuffled H3 mean-ratio pass {int(stack_pass.sum())}/{len(draws)} ({stack_pass.double().mean():.2%}); block pass {int(block_pass.sum())}/{block_pass.numel()} ({block_pass.double().mean():.2%})')
    r3 = bool((p <= .05).all())
    print('R3 three upper-tail ranks <=0.05:',r3)
    return r3


def power(pos,sh,loss,altloss,ix):
    print('\nSPECIFICITY: natural history paired to other poems’ current characters')
    print('30 paired blocks; 9 rotations each, all prompts kept; 10000 percentile draws seed 737105000; intervals 95%')
    baseline = sh.mean(1)
    gaps = 100*(pos-baseline)/pos
    print('block average rotated PR', a.fvec(baseline.mean(0),5))
    for k,name in enumerate(a.DEPTH):
        print(f'{name} natural minus rotated, % of natural (95% CI):', describe(gaps[:,k],ix))
    h3 = a.bars(sh)[1]
    print(f'rotated H3 {int(h3.sum())}/{h3.numel()} ({h3.double().mean():.2%}); blocks passing on rotation means {int(a.bars(baseline)[1].sum())}/{len(pos)}')
    print(f'raw NLL current, positions 1..80 ({len(pos)*10*80} targets per rotation): natural {loss.mean():.5f}; swapped {altloss.mean():.5f} nats')
    delta = altloss.mean(1)-loss
    print('NLL increase nats (95% CI)', describe(delta,ix))
    works = float(ci_of_mean(delta,ix)[0]) > .50
    lo,hi = ci_of_mean(gaps[:,-1],ix).tolist()
    conclusion = 'INCONCLUSIVE' if not works else ('NEAR-EQUIVALENT' if lo >= -5 and hi <= 5 else 'SEPARATED' if lo > 5 or hi < -5 else 'UNRESOLVED')
    print('positive control lower >0.50 nats:',works,'; final contrast ±5%:',conclusion)


def replicate(m):
    print('\nPHASE 2. Independent split-key reader and PR by trace, fresh seeds')
    page = Page(m.W)
    tablegap = max(a.peak(page.emb-m.embed), a.peak(page.read-m.unembed))
    prerr = abs(float(pr(page.emb) - a.sv_pr(m.embed)))
    print('table gaps max',f'{tablegap:.3e}', 'trace vs SVD PR', f'{prerr:.3e}')
    assert max(tablegap,prerr) < 1e-8
    ids = a.text_set(m,a.FRESH_START,a.FRESH_N,'fresh.jsonl')
    pos,sh,loss,alt,traces = natural_and_broken(m,page,ids)
    ix = t.randint(0,len(pos),(10000,len(pos)),generator=a.rng(737105000))
    r1,r2 = fresh_checks(m,page,ids,pos,traces,ix)
    del traces
    power(pos,sh,loss,alt,ix)
    r3 = shuffled_test(page,ids,pos)
    for item in ['blocks.tsv','shuffles.tsv']:
        print(item, 'sha256',a.sha(item))
    nr = sum([r1,r2,r3])
    print('R criteria met',f'{nr}/3')
    return 'REPLICATED' if nr==3 else 'PARTIALLY' if nr else 'FAILED'


def main():
    start = monotonic()
    print('D07-repl | daughter-eim1 |',Path.cwd().name,datetime.now().astimezone().isoformat())
    a.integrity('START')
    for src in ['analyze.py','anchor.py',a.daughter.__file__, Path(a.WDIR)/'config.json']:
        print(Path(src).name,'sha256',a.sha(src))
    t.set_num_interop_threads(1)
    m = a.load(threads=1)
    print(f'CPU torch {t.__version__}; dtype {m.embed.dtype}; threads={t.get_num_threads()} interop={t.get_num_interop_threads()} nice={os.nice(0)}')
    assert t.get_num_threads()==1 and t.get_num_interop_threads()==1
    result = 'FAILED'
    try:
        if a.anchor(m):
            result = 'PARTIALLY'
            result = replicate(m)
        with open('poem.txt','w',encoding='utf-8') as f:
            f.write(m.generate('~',80,temperature=0.85,seed=20261225)+'\n')
        print('outside study: poem.txt seed 20261225 sha256',a.sha('poem.txt'))
    except Exception:
        print('Incomplete run, provisional verdict:',result)
        raise
    finally:
        a.integrity('END')
    print('gates complete; elapsed seconds',f'{monotonic()-start:.1f}')
    print('D07-repl verdict:',result)


if __name__ == '__main__':
    with open('output.txt','w',encoding='utf-8') as receipt, redirect_stdout(Log(sys.stdout,receipt)), t.no_grad():
        try:
            main()
        except Exception:
            traceback.print_exc(file=sys.stdout)
            raise
