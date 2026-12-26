"""D94, output-only exploratory addendum. Run after analyze.py with dpy."""
import csv, hashlib, sys
from pathlib import Path
sys.dont_write_bytecode=True
assert Path.cwd()==Path(__file__).resolve().parent
base=Path('output.txt').read_bytes().split(b'\nEXPLORATORY APPENDIX')[0]
assert b'VERDICT D94 ' in base and b'weights unchanged' in base

def sha(b):return hashlib.sha256(b).hexdigest()
def table(name):
    assert sha(Path(name).read_bytes()).encode() in base
    with open(name,encoding='utf8') as f: return list(csv.DictReader(f,delimiter='\t'))
features=table('features.tsv'); tags=table('tags.tsv')
keep=[r for r in features if float(r['rN'])<.5 and float(r['rTag'])<.5 and float(r['rB'])>=.7]
assert (f'also B>=0.70={len(keep)}/{len(features)}').encode() in base
at=[r['atom'] for r in features if float(r['rN'])==.5 or float(r['rTag'])==.5 or float(r['rB'])==.7]
report=['EXPLORATORY APPENDIX — 2026-12-25; see ADDENDUM.md. No changes to primary gates.',f'primary output SHA256 {sha(base)}',f'tails.py SHA256 {sha(Path(__file__).read_bytes())}',f'rounded boundary cases={len(at)} {at}']
def tail(r,which):
    return r[which].endswith(':100') and len(r[which])==5
for title,rows in [('all',features),('lowTagNeuronStable',keep)]:
    sel=[r for r in rows if int(r['testN'])>=100]
    a={r['atom'] for r in sel if tail(r,'currentTop100')}
    b={r['atom'] for r in sel if tail(r,'prevTop100')}
    report.append(f'TOP100 {title} eligible={len(sel)}/{len(rows)} currentFixed={len(a)} prevFixed={len(b)} bigramFixed={len(a&b)} eitherFixed={len(a|b)}/{len(sel)} neitherFixed={len(sel)-len(a|b)}')
    if title=='lowTagNeuronStable':
        for r in sel:
            report.append(f"TAIL atom={r['atom']} current={r['currentTop100']} previous={r['prevTop100']} currentFixed={r['atom'] in a} prevFixed={r['atom'] in b}")
for title,allkey,leftkey in [('learned-A','rAtom','rMinusModal-A'),('ReLU','rNeuron','rMinusModal-N'),('state-0','rFrozen','rMinusModal-F')]:
    high=[r for r in tags if float(r[allkey])>=.60]
    remain=[r['row'] for r in high if r[leftkey]!='-' and float(r[leftkey])>=.60]
    report.append(f'TAG-TAIL {title} above r>=0.60 on both full and mode-removed: {len(remain)}/{len(high)} rows='+','.join(remain))
report.append('End exploratory appendix. Primary verdict unchanged; no further model access.')
appendix=('\n'+'\n'.join(report)+'\n').encode('utf8')
p=Path('output.txt'); prior=p.read_bytes()
if prior==base:
    with p.open('ab') as f: f.write(appendix)
assert p.read_bytes()==base+appendix
print('\n'.join(r for r in report if not r.startswith('TAIL ')))
