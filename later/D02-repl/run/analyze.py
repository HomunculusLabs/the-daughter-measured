"""Run inside 20261225-burn-D02-repl via dispatcher/dpy analyze.py."""
import sys
sys.dont_write_bytecode = True
import csv
import os
import traceback
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from time import monotonic

HERE = Path(__file__).resolve().parent
assert HERE == Path.cwd() and __debug__
PREREG = HERE / 'PREREG.md'
MODEL = Path('~/Projects/daughter-eim1/weights/daughter-eim1')
WEIGHTS = MODEL / 'model.safetensors'
ORIGINAL = HERE.parent / '20261224-wave1-D02'
EXPECTED = ('7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90', 'a53e3e7e71fa6d86b7bc840e3bb16b100c0ae5b816a0139db9d6aa7fdc54a71a')


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def report(line):
    print(line, flush=True)
    print(line, file=log, flush=True)


def integrity(when):
    actual = digest(WEIGHTS), digest(PREREG)
    report(f'{when} {datetime.now().astimezone().isoformat(timespec="seconds")} weights sha256={actual[0]}')
    report(f'{when} PREREG.md sha256={actual[1]}')
    assert actual == EXPECTED, 'integrity gate'


def machinery_tests():
    # At 90/90 inclusive vs one extra false alarm vs too few hits; exact .10 is off.
    x = t.arange(4).repeat_interleave(10)
    z = t.zeros((40, 6), dtype=t.float64)
    z[:9, :5] = 1
    z[10, 0] = 1
    z[10:12, 1] = 1
    z[8, 2] = 0
    z[10:12, 3] = 0.1
    z[10:12, 4] = 0.100001
    toy = Census(x,z)
    truth = [True, False, False, True, False, False]
    boundary = toy.strict.tolist() == truth and toy.fired.tolist() == [10, 11, 8, 9, 11, 0]
    report(f'Synthetic boundaries strict={toy.strict.tolist()} fires={toy.fired.tolist()} 90% inclusive and >10% strict: {boundary}')
    g = t.Generator().manual_seed(183759002)
    # Exhaust all score levels and all supported ids, no sorted-rank shortcuts.
    extra = t.randint(0, 6, (40, 40), generator=g).double()
    agree = 0
    for a in t.cat((z, extra), 1).t():
        got = upper_set(x, a, t.bincount(x))
        brute = []
        for level in a.unique().tolist():
            if level <= 0:
                continue
            fired = a >= level
            f = int(fired.sum())
            for c in range(4):
                h = int(((x == c) & fired).sum())
                brute.append((h/max(f,10),-f,-c,h))
        if got is None:
            agree += not brute
        else:
            c, cut, h, f, n = got
            agree += (h/max(f,n),-f,-c,h) == max(brute) and f == int((a >= cut).sum())
    report(f'Synthetic upper-set optimization vs brute force with ties={agree}/46')
    assert agree == 46, 'threshold search integrity'
    return boundary


def classify(m, tag, x, z):
    stats = Census(x,z)
    stats.check_strict(x,z)
    report(f'{tag} independent firing-index recount matched 256/256')
    stats.describe(tag, m, report)
    return stats


def agreement(k, a, b):
    same = int((a.groups == b.groups).sum())
    report(f'{k} class agreement={same}/256 ({same*100/256:.1f}%)')
    return same


def key_check(m, stats):
    path = ORIGINAL / 'census.tsv'
    report(f'D02 key {ORIGINAL.name}/census.tsv sha256={digest(path)}')
    with path.open(encoding='utf8', newline='') as file:
        rows = list(csv.DictReader(file, delimiter='\t'))
    bad = []
    done = set()
    eps_ok = fires_ok = 0
    for row in rows:
        u = int(row['layer'])*128 + int(row['neuron'])
        key = row['corpus'], u
        assert key not in done and 0 <= u < 256
        done.add(key)
        st = stats[row['corpus']]
        pair = (CLASSES[st.groups[u]], int(st.k90[u]))
        expected = (row['class'], int(row['K90']))
        if pair != expected:
            bad.append((key,pair,expected))
        eps_ok += f'{float(st.eps[u]):.3f}' == row['eps2']
        fires_ok += f'{int(st.fired[u])/st.size:.4f}' == row['fires']
    report(f'D02 original-vs-new class AND K90 exact={len(done)-len(bad)}/{len(done)}; also printed eps2={eps_ok}/{len(done)} fires={fires_ok}/{len(done)}')
    if bad:
        report(f'First key mismatches: {bad[:10]}')
    return len(done) == 512 and not bad


def phase1(reader):
    report('\nPHASE 1 | D02, runs/20261224-wave1-D02 (original Opus); replicate strict read result, not original PARTIALLY SUPPORTED forecast')
    rules = dict(primary=(1,24,1920,187,55,[[0,0,0,14,1,113],[0,0,0,48,6,74]],11),
                 replication=(101,240,19200,339,217,[[0,0,0,13,1,114],[0,0,0,50,5,73]],7))
    m = reader.m
    checks = {}
    stats = {}
    for tag, (seed, size, n, kinds, enough, mix, loose) in rules.items():
        page, acts, _ = natural(reader,tag,seed,size,True,report)
        x, z = page.flatten(), acts.flatten(0,1)
        st = stats[tag] = classify(m, tag, x, z)
        checks[tag] = (st.size, st.observed, st.eligible, st.mix, st.nloose) == (n, kinds, enough, mix, loose)
        for j, c in ((126,'見'), (95,'還')):
            p, r, fp = st.pair(j, m.id[c])
            checks[f'{tag} {j}'] = f'{r:.2f}' == '1.00' and (tag != 'primary' or f'{p:.2f}' == ('0.06' if j==126 else '0.04'))
        sweep(x, z, tag, m.vocab, report)
    checks['class agreement'] = agreement('primary/replication',stats['primary'],stats['replication']) == 235
    checks['key'] = key_check(m,stats)
    page, acts, h = natural(reader,'evening',99,1,True,report,draws=110,final_input=True,keep_h=True)
    checks['evening'] = shortcut(page,acts,h,20261224,'evening',report) == ([43,27],[301,297])
    failed = [k for k,v in checks.items() if not v]
    report(f'PHASE 1 ANCHOR {"FAILED" if failed else "PASS"} exact checks={len(checks)-len(failed)}/{len(checks)} failed={failed}')
    return not failed


def power(tag,x,z,permute):
    report(f'CALIBRATION {tag} labeled artificial responses: target=1 off-target=real unit j mod 256 divided by its peak times r; never used in generation')
    labels = t.arange(384)
    support = t.bincount(x, minlength=384)
    valid = support >= 5
    verdict = []
    shifted = None
    if permute:
        gen = t.Generator().manual_seed(183759001)
        shifted = t.cat([s[t.randperm(384, generator=gen)] for s in x.split(384)])
        assert t.equal(t.bincount(shifted, minlength=384),support)
        null = Census(shifted, z)
        report(f'{tag} within-prefix label shuffle seed=183759001 real strict={null.count}/256')
        verdict.append(null.count == 0)
    with Path(f'power-{tag}.tsv').open('w', encoding='utf8') as f:
        print('r\tid\tsupport\ttarget_hits\tall_fires\tstrict_correct\tstrict_wrong\thalf_correct', file=f)
        for r in (.08, .20):
            responses = z.index_select(1, labels%256)
            peaks = responses.amax(0)
            responses.mul_(r / peaks.masked_fill(peaks == 0, 1.))
            responses[t.arange(len(x)),x] = 1.
            fixed = Census(x,responses)
            half = Census(x,responses,frac=0.50)
            correct = fixed.strict & (fixed.lead == labels)
            wrong = fixed.strict & (fixed.lead != labels)
            right_half = half.strict & (half.lead == labels)
            wrong_half = half.strict & (half.lead != labels)
            n = int(valid.sum())
            report(f'{tag} plant r={r:.2f} eligible={n}/384 strict={int(correct.sum())}/{n} ({float(correct.sum())*100/n:.2f}%) misses={int((~correct & valid).sum())} wrong={int(wrong.sum())} half-cut={int(right_half.sum())}/{n} wrong_half={int(wrong_half.sum())}')
            verdict.append(t.equal(right_half,valid) and not bool(wrong_half.any()))
            if r == .08:
                verdict.append(t.equal(correct,valid) and not bool(wrong.any()))
                if permute:
                    shuffled = Census(shifted,responses)
                    report(f'{tag} within-prefix label shuffle plant r=0.08 strict={shuffled.count}/384')
                    verdict.append(shuffled.count == 0)
            for j in range(384):
                print(f'{r:.2f}',j,int(support[j]),int(fixed.hits[j,j]),int(fixed.fired[j]),int(correct[j]),int(wrong[j]),int(right_half[j]),sep='\t',file=f)
            del responses
    return all(verdict)


def phase2(reader, boundaries):
    report('\nPHASE 2 | newly generated seeds, streaming activations, no anchor data reused')
    m = reader.m
    summary, learned = {}, {}
    controls = [boundaries]
    for tag,start,size in [('A',183752000,24), ('B',183752100,240), ('C',183758000,480)]:
        page, acts, h = natural(reader, tag, start, size, False, report, keep_h=(tag=='A'))
        x, z = page.flatten(), acts.flatten(0, 1)
        summary[tag] = classify(m, tag, x, z)
        learned[tag] = sweep(x,z,tag,m.vocab,report)
        if tag == 'A':
            shortcut(page,acts,h,183759000,'A',report)
        if tag == 'B':
            agreement('A/B',summary['A'],summary['B'])
        if tag == 'C':
            agreement('B/C',summary['B'],summary['C'])
            transfer(learned['B'],x,z,'B->C',m.vocab,report)
            controls.append(power('C',x,z,False))
        if tag in ('B','C'):
            forced = 'cross'+tag
            fx, fz = crossed(reader,forced,page,acts,report)
            summary[forced] = classify(m,forced,fx,fz)
            learned[forced] = sweep(fx,fz,forced,m.vocab,report)
            if tag == 'C':
                agreement('crossB/crossC',summary['crossB'],summary['crossC'])
                transfer(learned['B'],fx,fz,'B->crossC',m.vocab,report)
                transfer(learned['crossB'],fx,fz,'crossB->crossC',m.vocab,report)
                controls.append(power('crossC',fx,fz,True))
            del fx, fz
    report(f'CALIBRATION {"PASS" if all(controls) else "FAIL"} boundary C crossC={controls}')
    strict = [summary[k].count for k in ('A','B','C')]
    forced = [summary[k].count for k in ('crossB','crossC')]
    report(f'Natural A/B/C strict per 256={strict}; forced crossB/crossC strict per 256={forced}; fresh natural poems={sum(summary[k].size for k in "ABC")//80} positions={sum(summary[k].size for k in "ABC")}')
    if max(strict[1:]) > 25:
        return 'FAILED'
    return 'REPLICATED' if max(strict)==0 and all(controls) else 'PARTIALLY'


def execute():
    global t, Census, CLASSES, upper_set, shortcut, sweep, transfer, natural, crossed
    start = monotonic()
    report('D02-repl | 20261225-burn-D02-repl | stock EIM-1 | strict current-token census')
    integrity('PRE')
    for path in [Path('analyze.py'),Path('measure.py'),Path('stream.py'),MODEL/'config.json',MODEL.parents[1]/'daughter.py']:
        report(f'{path.name} sha256={digest(path)}')
    sys.path.insert(0, str(HERE.parents[1]/'tools'))
    try:
        import torch as t
        from common import load
        m = load(threads=1)
    except Exception as exc:
        report(f'blocked: {exc}')
        integrity('POST')
        return 'BLOCKED'
    try:
        from stream import Stream, natural, crossed
        from measure import Census, CLASSES, upper_set, shortcut, sweep, transfer
        report(f'torch={t.__version__} CPU_threads={t.get_num_threads()} nice={os.nice(0)} dtype={m.embed.dtype} device={m.embed.device}')
        assert t.get_num_threads()==1 and os.nice(0)>=15
        report('Read rule: activation > 0.10 times dataset maximum; precision and recall >= 0.90 (90%), n>=5, highest mean among eligible ids. Loose: exactly one eligible at recall >= 0.90 and <=5% non-target fires. No mean gate on any-cut.')
        with t.inference_mode():
            reader = Stream(m)
            boundary = machinery_tests()
            ok = phase1(reader)
            if not ok:
                report('Stopped at anchor; no new-sample credit.')
                outcome = 'FAILED'
            else:
                outcome = phase2(reader, boundary)
            ritual = m.generate('~',80,temperature=0.85,seed=20261225)
            Path('poem.txt').write_text(ritual, encoding='utf8')
            report(f'poem.txt stock seed=20261225 excluded from analysis sha256={digest(Path("poem.txt"))}')
    finally:
        integrity('POST')
    report(f'Integrity PASS weights and registration unchanged; elapsed_s={monotonic()-start:.2f}')
    return outcome


if __name__ == '__main__':
    with Path('output.txt').open('w', encoding='utf8') as log:
        try:
            verdict = execute()
            report('D02-repl VERDICT '+verdict)
        except Exception:
            report('STOPPED before verdict: '+traceback.format_exc())
            raise
