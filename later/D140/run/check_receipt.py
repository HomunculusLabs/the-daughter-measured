"""Mechanical deliverable and arithmetic checks; no model imports."""
import csv, hashlib, json, re, statistics, itertools
from pathlib import Path
out=Path('output.txt').read_text()
assert 'END all gates PASS' in out and 'GATE' in out and ' FAIL' not in out
for fn in ('PREREG.md','analyze.py','frames.txt','fillers.txt','poem.txt','fresh_main.tsv','fresh_anchored.tsv','fresh_nonbreak.tsv','backgrounds.tsv','lyric_orders.tsv','lyric_slots.tsv'):
    assert hashlib.sha256(Path(fn).read_bytes()).hexdigest() in out,fn
assert Path('brief.md').read_text().startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# ')
assert re.findall(r'^## (.*)$',Path('brief.md').read_text(),re.M)==['Verified','What it means','Open questions']
assert len(Path('index_line.txt').read_text().splitlines())==1
obj=json.loads(Path('followups.json').read_text()); assert len(obj)<=2 and all(set(q)=={'title','goal'} for q in obj)
for name in ('brief.md','index_line.txt','followups.json'):
    words=re.findall(r'[DU]\d+[a-z]?|[+-]?\d+(?:\.\d+)?(?:/\d+)?%?',Path(name).read_text())
    missing=set(x for x in words if x not in out)
    print(name,len(words),'numbers, identifiers, signed values, fractions and percentages; missing:',sorted(missing))
    assert not missing

def read(fn):
    with open(fn) as f: return list(csv.DictReader(f,delimiter='\t'))
def close(a,b): assert abs(float(a)-float(b))<2e-8,(a,b)
avg=statistics.fmean
rows=read('lyric_orders.tsv')
for arm in ['stock','off']:
    rr=[r for r in rows if r['arm']==arm]; assert sorted(r['order'] for r in rr)==['1'+''.join(v)+'7' for v in itertools.permutations('23456')]
    for r in rr:
        close(r['total'],float(r['repeat'])+float(r['first']))
        assert int(r['gap'])==5-r['order'].index('6')
    sums={}
    for label,keys in [('all',('total',)),('first',('first',)),('repeat',('repeat',)),('pair',('hinge1','hinge2'))]:
        scores={r['order']:sum(float(r[k]) for k in keys) for r in rr}
        near=avg(v for o,v in scores.items() if o.endswith('67')); far=avg(v for o,v in scores.items() if not o.endswith('67'))
        z=scores['1234567']; allm=avg(scores.values()); sums[label]=[z-allm,near-allm,z-near,near-far]
        assert ' '.join(f'{x:+.5f}' for x in sums[label]) in out
    assert max(rr,key=lambda r:float(r['total']))['order']=='1234567'
    if arm=='stock':
        for k in ('pair','all'): assert f"{100*sums[k][1]/sums['all'][0]:.2f}%" in out
    print('OK',arm,'120 orders, ranks, components, G A R D')
for sample in ['main','anchored','nonbreak']:
    rows=read(f'fresh_{sample}.tsv'); assert len(rows)==49*6*5
    for r in rows:
        close(r['linked'],avg(float(r[k]) for k in ('Dxx','Dyy')))
        close(r['unlinked'],avg(float(r[k]) for k in ('Dxy','Dyx')))
        close(r['interaction'],float(r['linked'])-float(r['unlinked']))
    for arm in ['stock','off','matched-lag']:
        data={part:[float(r['interaction']) for r in rows if r['arm']==arm and r['part']==part and int(r['block'])<=48] for part in ('pair','start','completion','final','tail','whole')}
        for pair,start,end,final,tail,whole in zip(*data.values(),strict=True):
            close(pair,start+end);close(pair+tail,final);close(final,whole)
        line,=[s for s in out.splitlines() if s.startswith(f'F {sample} pair {arm} linked ')]
        assert f"interaction {avg(data['pair']):+.5f} " in line
        assert line.endswith(f"positive={sum(v>1e-10 for v in data['pair'])}/48")
    print('OK',sample,'crossings, means, signs, pre-final cancellation')
print('PASS')
