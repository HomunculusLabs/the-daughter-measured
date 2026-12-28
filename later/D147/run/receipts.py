"""Mechanical artifact and number checks for the run directory, no model calls."""
from pathlib import Path
import csv,hashlib,json,re,statistics
p=Path('output.txt');log=p.read_text();assert 'BLOCKED' not in log and ' FAIL' not in log
assert 'VERDICT D147 SUPPORTED 3/3' in log
assert all(Path(f).is_file() and Path(f).stat().st_size>0 for f in ('brief.md','PREREG.md','analyze.py','output.txt','index_line.txt','poem.txt'))
for f in ['PREREG.md','analyze.py','reader.py','sampling.py','fresh.txt','slots.tsv','extra.py','EXPLORATORY.md']:
    assert hashlib.sha256(Path(f).read_bytes()).hexdigest() in log,f
assert hashlib.sha256(log.split('\nPost-results appendix.')[0].encode()).hexdigest() in log
assert len(Path('index_line.txt').read_text().splitlines())==1
brief=Path('brief.md').read_text()
assert brief.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D147')
assert all('\n## '+label+'\n' in brief for label in ['Verified','What it means','Open questions'])
assert len(json.loads(Path('followups.json').read_text()))<=2
for f in ['brief.md','index_line.txt','followups.json']:
    tokens=re.findall(r'D\d+|(?<![\w.])[+-]?\d+(?:\.\d+)?(?:%|/\d+)?',Path(f).read_text())
    missing=[x for x in tokens if not re.search(r'(?<!\d)'+re.escape(x)+r'(?!\d)',log)]
    print(f,'numeric tokens',len(tokens),'missing',missing)
    assert not missing
with Path('slots.tsv').open() as f:rows=list(csv.DictReader(f,delimiter='\t'))
for side in ('ON','OFF'):
    lens=[]
    for key in ('first','一','兩','三','random'):
        z=[r for r in rows if r['bank']==key and r['mode']==side and r['donor']=='次']
        lens.append(len(z));assert len({r['seed'] for r in z})==len(z)
        values={n:statistics.mean(float(r[n]) for r in z) for n in z[0] if n not in ['bank','mode','seed','t','prev','next','donor'] and z[0][n]}
        for v in values.values():assert f'{v:.5f}' in log, (key,side,v)
        if key=='first':
            share=f"{100*values['D']/values['cardKL']:.2f}%";assert share in log
            print(side,'H, A, share','%+.5f %+.5f'%(values['card-cat'],values['add-card']),share)
    print(side,'n actual, 一, 兩, 三, random',lens)
print('Receipts: artifact hashes, sections, literal numbers and slot averages PASS')
