"""Mechanical file and number checks only. Does not require importing any model code."""
from pathlib import Path
import csv, re, json, hashlib, statistics
from collections import Counter

def rows(fn):
    with open(fn, encoding='utf8') as f:
        return list(csv.DictReader(f, delimiter='\t'))

def sha(fn):
    return hashlib.sha256(Path(fn).read_bytes()).hexdigest()

out=Path('output.txt').read_text()
assert 'COMPLETE. Hashes unchanged.' in out and 'GATE PASS cut1 premise' in out
for name in ['analyze.py','PREREG.md','poem.txt','fresh.jsonl']:
    assert sha(name) in out,name
for path in [Path('brief.md'),Path('index_line.txt'),Path('followups.json')]:
    text=path.read_text()
    if path.name=='brief.md':
        assert text.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D152')
        assert re.findall('^## (.*)$',text,re.M)==['Verified','What it means','Open questions']
    elif path.name=='index_line.txt': assert len(text.splitlines())==1
    else: assert len(json.loads(text))<=2
    toks=re.findall(r'[+-]?\d+(?:\.\d+)?(?:/\d+)?%?', text)
    missing=[tok for tok in toks if not re.search(r'(?<![0-9])'+re.escape(tok)+r'(?![0-9])',out)]
    print(path,'numeric tokens:',len(toks),'missing:',missing)
    assert not missing

poems=[json.loads(line) for line in Path('fresh.jsonl').read_text().splitlines()]
assert [p['seed'] for p in poems]==list(range(91520001,91520241))
assert all(len(p['text'])==81 and p['text'].startswith('~') for p in poems)
cs=rows('counts.tsv')
assert len(cs)==384
for subset,key in [(poems,'all'),(poems[:120],'first'),(poems[120:],'last')]:
    c=Counter(''.join(row['text'] for row in subset).replace(' ','␠').replace('\n','⏎'))
    assert Counter({d['token']:int(d[key]) for d in cs})==c
print('poems and all three histograms matched')
for k in ['E','P','W','first120','last120']:
    path='draws-'+k+'.tsv'
    assert sha(path) in out
    r=rows(path)
    assert [int(x['draw0']) for x in r]==list(range(1999))
    block=out.split('=== '+k+' positions=')[1].split('===')[0]
    if k in ['E','P','W']:
        sy=rows('transpositions-'+k+'.tsv')
        assert len(sy)==377 and len({x['donor'] for x in sy})==377
        assert not {x['token'] for x in sy}.intersection('~。？！，⏎␠')
        stock=float(sy[0]['F'])
        assert f'stock PR={stock:.5f}' in block
        for j in 'ABC':
            vals=[float(x[j])-float(x['F']) for x in sy]
            assert f'{j}-F positive={sum(y>1e-8 for y in vals)}/377' in block
            assert f'{j}-F={statistics.fmean(vals):+.5f}' in block
        for key in ('intact.loose','intact.pin','intact.lengths_only','stop.A','stop.B','stop.C','stop.F','S7-intact.natural','S7-intact.rotated'):
            a=[float(x[key]) for x in r]
            line=next(row for row in block.splitlines() if f'mean={statistics.fmean(a):.5f} ' in row)
            assert f'<=stock {sum(y<=stock for y in a)}/1999 ' in line
    for prefix in ['stop','S7-context']:
        a,b,c,f=([float(x[prefix+'.'+s]) for x in r] for s in 'ABCF')
        m=statistics.fmean
        joint=m(a)-m(f); I=m(b)+m(c)-m(a)-m(f)
        L=(m(a)-m(b)+m(c)-m(f))/2
        assert f'I {I:+.5f} ' in block and f'L/joint={L/joint:.2%}' in block
        print(k,prefix,'joint',f'{joint:+.5f}','L',f'{L/joint:.2%}','I',f'{I:+.5f}')
print('Receipt checks passed')
