"""Mechanical ledger and receipt checks, not an adjudication. Run with dpy receipts.py."""
import csv, hashlib, json, math, re, sys
from pathlib import Path
sys.dont_write_bytecode=True

def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
log=Path('output.txt').read_text()
assert 'GATES PASS hashes unchanged; D192 completed.' in log
assert 'D192 SUPPORTED 5/5' in log
assert log.count(digest('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors'))==2
for fn in ['PREREG.md','analyze.py','poem.txt','frames.tsv','frame_scores.tsv']:
    assert digest(fn) in log,fn
brief=Path('brief.md').read_text()
assert brief.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D192')
assert re.findall(r'^## (.+)$',brief,re.M)==['Verified','What it means','Open questions']
assert len(Path('index_line.txt').read_text().splitlines())==1
qs=json.loads(Path('followups.json').read_text())
assert 0<len(qs)<=2 and all(set(x)=={'title','goal'} for x in qs)
for name in ['brief.md','index_line.txt','followups.json']:
    numbers=re.findall(r'D\d+|L\dH\d|[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?(?:/\d+|%)?',Path(name).read_text())
    missing=[n for n in numbers if n not in log]
    print(name,'numeric literals',len(numbers),'missing',missing)
    assert not missing
with open('frames.tsv') as f:
    frames=list(csv.DictReader(f,delimiter='\t'))
assert len(frames)==320 and len({r['firstSeed'] for r in frames})==len(frames)
for i,r in enumerate(frames):
    assert int(r['frame'])==i and int(r['firstSeed'])==7700000+4*i
    assert len(set(r['A']+r['B']+r['C']+r['hanCue']+r['hanFollowers']))==18
with open('frame_scores.tsv') as f:
    rows=list(csv.DictReader(f,delimiter='\t'))
assert len(rows)==320 and len(rows[0])==610
means={key:math.fsum(float(r[key]) for r in rows)/len(rows) for key in rows[0] if key!='frame'}
for key,mean in means.items():
    pattern=' '.join(key.split('.',2))+f' {mean:+.6f}   95% '
    assert pattern in log,(key,mean)
for r in rows:
    for pre in ['dot.','hanSigns.','hanWords.']:
        for version in ['stock.','noL1H1.']:
            x=lambda k:float(r[pre+version+k])
            assert abs(x('all')-x('last')-x('B'))<1e-10
            assert abs(x('patch_sym_cues')+x('patch_sym_signs')+x('patch_sym_Qhistory')-x('B'))<1e-10
for label,name in [('None','none'),('Last only','last'),('First four only, last different','stem'),('All five','all')]:
    assert f"| {label} | {means['dot.stock.'+name]:+.6f} | {means['dot.stock.'+name+'_share']:.6f} |" in brief
for label,name in [('Both earlier stops','cues'),('Both following signs','signs'),('Current stop','Qhistory')]:
    v=[means['dot.stock.patch_'+k+'_'+name] for k in ('fromMinus','toPlus','sym')]
    assert f'| {label} | {v[0]:+.6f} | {v[1]:+.6f} | {v[2]:+.6f} |' in brief
for d,label in enumerate(['Last','Second','Third','Fourth','Fifth'],1):
    x,ci=re.search(r'^dot stock site'+str(d)+r' (\S+) .*99% (\[.*?\])',log,re.M).groups()
    assert f'| {label} | {x} | {ci} |' in brief
print('Checks passed:',len(frames),'frames;',len(means),'means; numeric tables and file digests match. output.txt sha256',digest('output.txt'))
