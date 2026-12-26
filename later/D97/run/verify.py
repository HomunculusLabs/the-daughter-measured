"""Mechanical receipt checks, no model inference or imports. Run with dpy verify.py."""
import csv
import hashlib
from pathlib import Path
import re
import statistics as stats
import sys
sys.dont_write_bytecode=True
here=Path(__file__).resolve().parent
assert here==Path.cwd()
report=(here/'output.txt').read_text(encoding='utf8')
lines=report.splitlines()
checks=[]
def need(label, test):
    if not test:
        print('FAIL',label)
        raise AssertionError(label)
    checks.append(label)
    print('PASS',label)

def num_checks(fn):
    txt=Path(fn).read_text(encoding='utf8')
    numbers=set(re.findall(r'[+\-]?\d+(?:\.\d+)?(?:e[+\-]?\d+)?',txt))
    bad=sorted(k for k in numbers if k not in report)
    need(f'{fn} numeric receipts, {len(numbers)} unique: missing={bad}', not bad)
    print('checked:', ' '.join(sorted(numbers)))

for fn in ['PREREG.md','analyze.py','donors.tsv']:
    sha=hashlib.sha256(Path(fn).read_bytes()).hexdigest()
    need(f'{fn} sha256 {sha}',sha in report)
sha=hashlib.sha256((Path.home()/'Projects/daughter-eim1/weights/daughter-eim1/model.safetensors').read_bytes()).hexdigest()
need('weight start=finish=live '+sha,sha=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90' and report.count(sha)>=2)
need('output finished',lines[-1].startswith('VERDICT D97') and 'BLOCKED' not in report and 'Traceback' not in report)
gates=[s for s in lines if s.startswith('GATE ')]
need(f'analysis gates passed ({len(gates)})',len(gates)>=12 and all(' PASS ' in s for s in gates))
need('stock poem recorded verbatim',repr(Path('poem.txt').read_text(encoding='utf8')[:-1]) in report)
need('table replicated verbatim', Path('donors.tsv').read_text(encoding='utf8') in report)
with open('donors.tsv',encoding='utf8') as f:
    rows=list(csv.DictReader(f,delimiter='\t'))
need('all positive-count donors',len(rows)==len({r['donor'] for r in rows})==374 and all(int(r['count'])>0 for r in rows))
for s in ['W','R']:
    def col(name): return [float(r[s+'_'+name]) for r in rows]
    avg={key: stats.mean(col(key)) for key in ['stock','full','tag','sound']}
    gains=[a-b for a,b in zip(col('stock'),col('full'))]
    lead=next(ln for ln in lines if ln.startswith(s+' stock='))
    for field in ['stock','full']:
        pretty=float(re.search(field+r'=(\d+\.\d+)',lead).group(1))
        need(f'{s} {field} KL from table {avg[field]:.8f}',abs(avg[field]-pretty)<1e-6)
    for field in ['full','tag','sound']:
        removed=100*(1-avg[field]/avg['stock'])
        need(f'{s} {field} removed {removed:.2f}%',f'{removed:.2f}%' in report)
    need(f'{s} improved count',f'improved={sum(x>0 for x in gains)}/374' in lead)
    need(f'{s} unique first',f'unique first={sum(map(int,col("unique")))}/374' in report)
    need(f'{s} rank median',f'median rank={stats.median(col("rank")):.1f}' in report)
    need(f'{s} median beaten',f'median beaten={stats.median(col("beat")):.6f}' in report)
used=[r for r in rows if int(r['H_n'])>0]
n=sum(int(r['H_n']) for r in used)
need('H held-out sample count',f'{n} scored' in report and len(used)>0)
for key,tag in [('H_place','placement'),('H_next','continuation')]:
    val=stats.mean(float(r[key]) for r in used)
    need(f'H {key} macro {val:+.8f}',abs(float(re.search('H macro.*?'+tag+r'=([+\-]\d+\.\d+)',report).group(1))-val)<1e-6)
    wt=sum(float(r[key])*int(r['H_n']) for r in used)/n
    need(f'H {key} micro {wt:+.8f}',abs(float(re.search('H micro.*?'+tag+r'=([+\-]\d+\.\d+)',report).group(1))-wt)<1e-6)
both=sum(float(r['H_place'])>0 and float(r['H_next'])>0 for r in used)
need('H both improvements',f'both={both}/{len(used)}' in report)
need('all probes scored',sum(s.startswith('probe ') for s in lines)==6 and sum(' full/stock first=' in s for s in lines)==6)
need('brief format',all(x in Path('brief.md').read_text() for x in ['tags: [daughter-eim1, brief, runner-astra]', '# D97','## Verified','## What it means','## Open questions']))
need('one index line',len(Path('index_line.txt').read_text().splitlines())==1)
for fn in ['brief.md','index_line.txt']: num_checks(fn)
print(f'ALL PASS ({len(checks)} checks)')
Path('verify.txt').write_text('\n'.join('PASS '+label for label in checks)+f'\nALL PASS ({len(checks)} checks)\n',encoding='utf8')
