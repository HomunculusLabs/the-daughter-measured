"""Mechanical receipt checks only. dpy verify.py after brief and index are written."""
import csv
import hashlib
import math
from pathlib import Path
import re
import statistics

HERE = Path(__file__).resolve().parent
assert Path.cwd() == HERE
raw = Path('output.txt').read_text()
report = Path('verify.txt').open('w', encoding='utf-8')


def log(text):
    print(text)
    print(text, file=report, flush=True)


def check(name, condition):
    log(('OK ' if condition else 'ERROR ') + name)
    if not condition:
        raise ValueError(name)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    with open(path, encoding='utf-8') as f:
        return [{k:float(v) for k,v in row.items()} for row in csv.DictReader(f, delimiter='\t')]


def total(rows, name):
    return math.fsum(row[name] for row in rows)


def printed(label, point):
    check(f'{label}: {point:.5f}', label+f': {point:.5f} [' in raw)


def rho(values, start):
    # Constants in position.2 have reverse-distance order with k=0 and 2 tied.
    def ranks(xs):
        return [(sum(y<v for y in xs) + sum(y<=v for y in xs))/2 for v in xs]
    return statistics.correlation(ranks([-abs(k-1) for k in range(start,21)]), ranks(values[start:]))


check('complete', 'D09-repl VERDICT:' in raw and 'Integrity PASS' in raw)
check('anchor digits', all(s in raw for s in ('ANCHOR gates 18/18 PASS', '834/1032 = 0.808; uniform 0.095', '300/1440 = 0.208', 'Spearman k=0..20 0.698')))
for path in ['analyze.py', 'PREREG.md', 'poem.txt', 'poem-sums.tsv', 'cue-trials.tsv', 'replay.tsv']:
    check(path+' digest', digest(path) in raw)
weight = Path('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')
check('weights start, end, now', raw.count(digest(weight)) == 2)
check('registration start, end, now', raw.count(digest('PREREG.md')) == 2)
rows = read('poem-sums.tsv')
check('consecutive fresh seeds', [r['seed'] for r in rows] == list(range(1709257101,1709259149)))
check('per poem eligibility, totals', all(0<=r['hit']<=r['eligible']<=r['rows']==sum(r[f'win_{i}'] for i in range(6))==60 for r in rows))
check('per poem near', all(r['near']==r['win_0']+r['win_1']+r['win_2'] for r in rows))
check('per poem mass', all(math.isclose(r['bTotal'],sum(r[f'mass_{i}'] for i in range(6)),abs_tol=1e-10) for r in rows))
for label, num, den in [('top match | eligible','hit','eligible'), ('uniform | eligible','uniform','eligible'), ('near k<=2','near','rows'), ('without shifted half','hitNoShift','eligible'), ('without current half','hitNoCurrent','eligible'), ('without position.2','hitBare','eligible')]:
    printed(label, total(rows,num)/total(rows,den))
profile = [total(rows, f'k_{k}') for k in range(21)]
for a in (0,2):
    printed(f'Spearman k={a}..20',rho(profile,a))
replay = read('replay.tsv')
check('exactly held-out poems', [r['seed'] for r in replay] == [r['seed'] for r in rows[1024:]])
check('replay subset', all(d['eligible']==e['eligible'] and d['own']<=e['hit'] and d['own']<=d['covered']<=d['eligible'] and 0<=d['replay']<=d['covered'] for d,e in zip(replay,rows[1024:])))
printed('coverage', total(replay,'covered')/total(replay,'eligible'))
printed('own on covered',total(replay,'own')/total(replay,'covered'))
printed('replayed on covered',total(replay,'replay')/total(replay,'covered'))
printed('own minus replay',(total(replay,'own')-total(replay,'replay'))/total(replay,'covered'))
trials = read('cue-trials.tsv')
check('at most one per fresh seed', len({r['seed'] for r in trials})==len(trials) and {r['seed'] for r in trials} <= {r['seed'] for r in rows})
check('eligible distant disjoint pairs', all(max(r['j'+x] for x in 'ABCD')<=68 and len({r['j'+x]-d for x in 'ABCD' for d in range(2)})==8 for r in trials))
check('switch and unrelated sham recomputed from margins', all(r['switch']==(r['diffA']>0>r['diffB']) and r['sham']==(r['diffC']>0>r['diffD']) for r in trials))
check('global pair win recounted', all(r['both']==(r['winnerA']==r['jA'] and r['winnerB']==r['jB']) and r['shamBoth']==(r['winnerC']==r['jA'] and r['winnerD']==r['jB']) for r in trials))
for label,key in [('A→a and B→b (pair switch)','switch'), ('C→a and D→b (unrelated sham)','sham'), ('both hits against all 80 slots','both')]:
    printed(label, total(trials,key)/len(trials))
printed('paired switch minus sham', (total(trials,'switch')-total(trials,'sham'))/len(trials))
brief = Path('brief.md').read_text()
index = Path('index_line.txt').read_text()
check('brief headings',all(x in brief for x in ['tags: [daughter-eim1, brief, runner-astra]', '\n# D09-repl', '\n## Verified', '\n## What it means', '\n## Open questions', 'deviations: none']))
check('one index line',len(index.splitlines())==1)
verdict=raw.split('D09-repl VERDICT: ')[-1].strip()
check('verdict in brief and index',verdict in brief and verdict in index)
for name, text in [('brief',brief), ('index',index)]:
    tokens = set(re.findall(r'\d+(?:\.\d+)?(?:e[+-]?\d+)?',text))
    missing = sorted(x for x in tokens if not re.search(r'(?<!\d)'+re.escape(x)+r'(?!\d)', raw))
    log(f'{name} numeric literals ({len(tokens)}): '+ ' '.join(sorted(tokens)))
    check(f'{name} missing {missing}',not missing)
log('All mechanical checks PASS')
