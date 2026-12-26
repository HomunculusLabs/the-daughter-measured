"""Mechanical consistency checks only; does not run any model or edit any files."""
from pathlib import Path
from collections import Counter
from hashlib import sha256
import csv
import json
import re

assert __debug__ and Path.cwd() == Path(__file__).resolve().parent
out = Path('output.txt').read_text()
brief = Path('brief.md').read_text()
index = Path('index_line.txt').read_text()
assert brief.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# ')
assert re.findall(r'^## (.*)$', brief, flags=re.M) == ['Verified', 'What it means', 'Open questions']
assert 'deviations: none' in brief.lower()
assert len(index.splitlines()) == 1 and 'REPLICATED' in index and 'REPLICATED' in brief
assert out.rstrip().endswith('D02-repl VERDICT REPLICATED')
assert 'PHASE 1 ANCHOR PASS' in out and 'CALIBRATION PASS' in out
notes = json.loads(Path('followups.json').read_text())
assert len(notes) <= 2 and all(set(n) == {'title','goal'} for n in notes)
for file, text in [('brief.md',brief),('index_line.txt',index),('followups.json',str(notes))]:
    vals = re.findall(r'(?:\d+(?:\.\d+)?(?:/\d+)?%?)',text)
    missing = [v for v in vals if v not in out]
    print(f'{file}: {len(vals)} numeric tokens checked with fractions and percentages, missing={missing}')
    assert not missing
home = Path('~/Projects/daughter-eim1/weights/daughter-eim1')
for f, expected in ((home/'model.safetensors',2), (Path('PREREG.md'),2), (Path('analyze.py'),1), (Path('stream.py'),1), (Path('measure.py'),1), (Path('poem.txt'),1), (home/'config.json',1), (home.parents[1]/'daughter.py',1), (Path('../20261224-wave1-D02/census.tsv'),1)):
    assert out.count(sha256(f.read_bytes()).hexdigest()) == expected, f
print('Code, stock model, original answer key, registration and ritual poem digest receipts match.')

def tsv(path):
    with Path(path).open(encoding='utf8',newline='') as handle:
        return list(csv.DictReader(handle,delimiter='\t'))

names = ('primary','replication','A','B','C','crossB','crossC')
key = {(row['corpus'],row['layer'],row['neuron']):(row['class'],row['K90']) for row in tsv('../20261224-wave1-D02/census.tsv')}
assert len(key)==512
vocab = json.loads((home/'config.json').read_text())['vocab']
support = {}
seen_seeds = set()
for tag in (*names[:5],'evening'):
    first, end, count, draws = map(int,re.search(fr'^Generate {tag} seeds=(\d+)\.\.(\d+) poems=(\d+) draws=(\d+)',out,re.M).groups())
    poems = [json.loads(line) for line in Path(f'poems-{tag}.jsonl').read_text().splitlines()]
    assert len(poems) == count and [p['seed'] for p in poems] == list(range(first,end+1))
    assert not seen_seeds.intersection(range(first,end+1))
    seen_seeds.update(range(first,end+1))
    assert all(p['text'][0]=='~' and len(p['text'])==draws+1 and '＊' not in p['text'] for p in poems)
    hist = Counter(''.join(p['text'][:-1] for p in poems))
    support[tag] = [hist[c] for c in vocab]
    assert sum(support[tag])==count*draws
for tag in names:
    if tag.startswith('cross'):
        support[tag] = [158]*len(vocab)
    n = support[tag]
    census = tsv(f'census-{tag}.tsv')
    cuts = tsv(f'cuts-{tag}.tsv')
    assert len(census) == len(cuts) == 256
    for j,row in enumerate(census):
        assert (int(row['layer']),int(row['neuron'])) == divmod(j,128)
        if tag in names[:2]:
            assert key[(tag,row['layer'],row['neuron'])] == (row['class'],row['K90'])
        c = int(row['modal_id'])
        assert int(row['n_top']) == n[c]
        assert float(row['precision']) == int(row['hits'])/int(row['fires'])
        assert float(row['recall']) == int(row['hits'])/n[c]
        r = cuts[j]
        s, a, b = int(r['support']),int(r['hits']),int(r['fires'])
        assert s >= 5 and s == n[int(r['id'])]
        assert int(r['passes']) == int(10*a>=9*max(b,s))
        assert min(float(r['P']),float(r['R'])) >= float(row['best_min_PR'])
    best = max(float(row['best_min_PR']) for row in census)
    assert f'{tag} max min(P,R)={best:.6f}' in out
    assert f'{tag} positions={sum(n)} observed={sum(v>0 for v in n)} eligible={sum(v>=5 for v in n)}/384 ineligible={sum(v<5 for v in n)} unseen={n.count(0)} strict=0/256 loose={sum(x["loose_char"] != "-" for x in census)}/256' in out
    assert all(r['class']!='detector' for r in census)
    assert f'{tag} any-cut in-sample={sum(int(r["passes"]) for r in cuts)}/256' in out
    if tag in ('C','crossC'):
        sensors = tsv(f'power-{tag}.tsv')
        assert len(sensors)==768
        for r in sensors:
            eligible = int(n[int(r['id'])] >= 5)
            assert int(r['support']) == int(r['target_hits']) == n[int(r['id'])]
            assert int(r['half_correct']) == eligible
            assert int(r['strict_correct']) == int(eligible and 10*int(r['target_hits']) >= 9*int(r['all_fires']))
        for rate in ('0.08','0.20'):
            hits=sum(int(r['strict_correct']) for r in sensors if r['r']==rate)
            enough = sum(v>=5 for v in n)
            assert f'{tag} plant r={rate} eligible={enough}/384 strict={hits}/{enough}' in out
    print(f'{tag} PASS: denominators, support, fixed and swept summaries'+(', sensor ledger' if tag in ('C','crossC') else ''))
print('All receipt checks passed.')
