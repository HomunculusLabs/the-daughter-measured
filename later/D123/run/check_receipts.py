"""Mechanical checks of artifact consistency, not hypothesis adjudication. Run with campaign dpy."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
from collections import defaultdict
import gzip, hashlib, json, re, math

def main():
    output=Path('output.txt').read_text()
    for f in ['PREREG.md','analyze.py','SUPPLEMENT.md','supplement.py','pairs.jsonl.gz','~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors']:
        with open(f,'rb') as stream: h=hashlib.file_digest(stream,'sha256').hexdigest()
        assert output.count(h)>=2,(f,h)
    assert 'FAIL' not in output and 'D123 SUPPLEMENT COMPLETE' in output and 'D123 COMPLETE' in output
    assert Path('poem.txt').read_text().replace('\n','⏎').replace(' ','␣') in output
    print('PASS: weight, script, data, prereg pins; end markers, poem')
    r=defaultdict(dict)
    with gzip.open('pairs.jsonl.gz','rt') as f:
        for line in f:
            d=json.loads(line); k=d['panel']; s=d['seed']; assert s not in r[k]
            assert all(math.isfinite(v) for v in d.values() if isinstance(v,float))
            assert abs(d['RN11']-d['RT11']-d['G11'])<2e-9
            assert abs(d['G11']-d['Bavg']-d['Havg']-d['G00'])<2e-9
            r[k][s]=d
    for panel,rows in r.items():
        n=len(rows); assert n==(512 if panel[0] in 'QM' else 640)
        g=sum(p['G11'] for p in rows.values())/n
        assert f'{panel} n={n} G={g:+.5f} ' in output
    for panel in ('Q','M'):
        a,b=r[panel+'3'],r['Q16']; assert a.keys()==b.keys()
        assert sum(a[i]['G11']<0<b[i]['G11'] for i in a)==424 and all(a[i]['G11']<b[i]['G11'] for i in a)
    assert all(r['moveX'][q]['G11']<d['G11'] for q,d in r['natural_12-20'].items())
    for k,p in r.items():
        if k[0] not in 'QM':continue
        assert p.keys()==r['Q16'].keys()
        for i,d in p.items():
            assert d['k']==int(k[1:]) and d['end']==d['j']+1+d['k']
            assert (d['end']==r['Q16'][i]['end'] if k[0]=='Q' else d['j']==r['Q16'][i]['j'])
    print('PASS: complete paired panels, matched positions, finite values, additive identities, stored means and reversal counts')
    b=Path('brief.md').read_text(); line=Path('index_line.txt').read_text()
    assert b.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D123')
    assert all('\n## '+s+'\n' in b for s in ('Verified','What it means','Open questions'))
    assert len(line.splitlines())==1 and 'SUPPORTED 4/4' in output and 'SUPPORTED 4/4' in line
    assert len(json.loads(Path('followups.json').read_text()))<=2
    for name,text in [('brief',b),('index',line)]:
        numbers=re.findall(r'[+-]?\d+(?:\.\d+)?(?:e[-+]?\d+)?(?:/\d+)?',text,re.ASCII)
        missing=[s for s in numbers if s not in output]
        print(name,'numeric occurrences',len(numbers),'missing literals',missing)
        assert not missing
        for z in set(numbers):
            if '.' in z:
                assert re.search(r'(?<![.\d])'+re.escape(z)+r'(?!\d)',output),z
    print('PASS: required format, literal coverage, exact signed decimals; mechanical checks only')

if __name__=='__main__':main()
