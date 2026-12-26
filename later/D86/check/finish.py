"""Join measured receipts and explicit review caveats; use dpy from this directory."""
import sys, os
sys.dont_write_bytecode=True
from pathlib import Path
from datetime import datetime
import hashlib, csv, gzip, math, re
root=Path(__file__).resolve().parent
assert root==Path.cwd() and root.name=='20261225-burn-D86-v'
os.environ['TMPDIR']=str(root)
src=root.with_name('20261225-burn-D86')
checkpoint=Path('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')
sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
orig=(src/'output.txt').read_text()
r=(root/'receipts.txt').read_text()
run=(root/'replicate.txt').read_text()
assert r.endswith('RECEIPTS OK\n') and 'primary replication and restorations complete' in run
assert 'GATE FAIL' not in orig and 'D86 run complete; integrity gates passed' in orig
assert 'DIFFERENCE in free records' not in run
assert 'reviewer PREREG '+sha(root/'PREREG.md') in run
assert 'WEIGHT START '+sha(checkpoint) in run
assert 'WEIGHT END '+sha(checkpoint) in run
assert 'reviewer PREREG end '+sha(root/'PREREG.md') in run
assert '8/8 OK' in run and run.count('choice differences 0\n')==10
for arm in ['stock','F32','F16','T8','G8','H8','T4','T8m','G8m','H8m']:
    assert f"'{arm}': 0" in run.split('first 256 free mismatches')[1].splitlines()[0]
assert 'reduction +99.8991%' in run and 'reduction +78.1986%' in run and 'reduction +4.9980%' in run
for name in ['brief.md','index_line.txt','analyze.py','poem_stats.tsv.gz','PREREG.md','poem.txt']:
    assert sha(src/name) in r
for name in ['brief.md','index_line.txt']:
    for token in re.findall(r'-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?(?:/\d+)?%?',(src/name).read_text()):
        assert token in orig

# Post-inspection sensitivity for zero discordances, at the poem level.
with gzip.open(src/'poem_stats.tsv.gz','rt') as f:
    rows=[row for row in csv.DictReader(f,delimiter='\t') if row['arm']=='F32']
n=len(rows); assert n==4096 and all(int(row['replay_prefix'])==80 for row in rows)
assert 'stock no generated ＊; page SHA256=' in orig
assert re.search('stock no generated ＊; page SHA256=(\\w+)',orig)[1]==re.search('F32 no generated ＊; page SHA256=(\\w+)',orig)[1]
mean_e=sum(int(row['eligible']) for row in rows)/n
alpha=.05
pmax=-math.expm1(math.log(alpha/2)/n)
emin=mean_e-79*math.sqrt(math.log(2/alpha)/(2*n))
assert emin>79*pmax
limits=[.015,.10,.20,.015]
bounds=[(78/79)*pmax,40*pmax,80*pmax,79*pmax/emin]
assert all(v<lim for v,lim in zip(bounds,limits))
count=sum(1 for line in run.splitlines() if 'entire token hash match True' in line)
seen=[int(s) for s in re.findall(r'through seed \d+ A n (\d+)',run)]
confirmed=[int(s) for s in re.findall(r'^REPLICATE \S+ n (\d+)',run,re.M)]
assert len(confirmed)>=9
verifyn=max(confirmed)
assert all(confirmed.count(s)==9 for s in set(confirmed))
assert 'entire token hash match False' not in run
assert not any(int(v) for v in re.findall(r'free \S+ record differences (\d+)',run))
assert all(int(v)==0 for v in re.findall(r'prefix differences (\d+)',run))
if verifyn==2048: assert 'full A checked 163840 stock contexts per variant' in run
extra=root/'small_kl.txt'
if extra.exists():
    assert 'F32 stable check PASS' in extra.read_text() and 'end '+sha(checkpoint) in extra.read_text()
out=root/'output.txt'
with out.open('w') as f:
    def report(*s): print(*s,file=f)
    report('D86-v independent verification |',datetime.now().astimezone().isoformat())
    report('Review preregistration',sha(root/'PREREG.md'))
    report('D86 output SHA256',sha(src/'output.txt'))
    report('Verification code + receipt hashes:')
    for name in ['receipts.py','receipts.txt','replicate.py','replicate.txt','finish.py','audit.md']: report(name,sha(root/name))
    report('FULL STATISTICS: reread 40960 records, 54 endpoint estimates and 108 interval endpoints, 2000 paired replicates per test, decisions match.')
    nf=4096 if count==10 else 256
    report('MODEL: independently regenerated',nf,'paired poems for all 10 arms (stock plus 9 variants):',nf*10,'poems,',nf*10*80,'generated characters; first 128 per arm / 10240 choices per arm checked against direct forward.')
    report('Independent fixed-stock law from original weights checked through',verifyn,'poems,',verifyn*80,'prefixes for each of 9 variants;',verifyn*80*9,'comparisons. Max batches reached',max(seen),'poems.')
    report('Entire free-writing token array hashes matched',count,'of 10 arms.', 'All per-poem records and all replays agree.' if count==10 else 'See log for completed arms only.')
    if extra.exists():
        report('Numerical stress check script and log hashes',sha(root/'small_kl.py'),sha(extra))
        report(extra.read_text())
    report('Post-inspection F32 sensitivity (not a verdict gate); conditional on independent paired poems; 95% joint coverage via union bound, one-sided error',alpha/2,'each.')
    report('Mismatches 0/4096; exact-binomial upper',pmax,'stock eligible mean',mean_e,'Hoeffding lower',emin,'variant lower',emin-79*pmax)
    for key,z,b in zip(['distinct','愛你','marks','closure'],bounds,limits): report(key,'conservative absolute bound',f'{z:.9f}','vs margin',f'{b:.3f}', 'inside')
    report('These are sensitivity bounds, not replacement confidence intervals. The preregistered F32 empirical bootstrap of identical pairs is degenerate.')
    report('\n--- Review of scope, sources, controls and language ---\n'+(root/'audit.md').read_text())
    report('\n--- Full statistics and numeric crosswalk from receipts.py ---\n'+r)
    report('\n--- Independent in-memory model test from replicate.py ---\n'+run)
    report('Final on-disk SHA256',sha(checkpoint)); report('D86-v checks complete')
print('output bytes',out.stat().st_size,'sha256',sha(out),'verified_n',verifyn,'complete_free_hashes',count)
