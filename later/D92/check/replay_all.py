"""D92-v exhaustive replay of the main free-generation arms. Run AFTER model_check.py here via dpy."""
import sys
sys.dont_write_bytecode=True
from model_check import setup, replay, sha, weights, wanted, time, start, Path, json
sys.stdout=Path('replay.txt').open('w',buffering=1)
m,arms,texts,_=setup()
counts=json.loads(Path('model.json').read_text())['checks']
assert len(texts)==len(counts)
checked={}
for k in 'BOM':
    saved=texts[k]
    m.embed=arms[k]
    assert counts[k]==192 and len(saved)==1536
    checked[k]=replay(m,saved,list(range(192,len(saved))))+counts[k]
    assert checked[k]==len(saved)
    print('cumulative main coverage (incl model_check.py)',len(checked),sum(checked.values()),'last arm',k,'elapsed',round(time.monotonic()-start,2))
print('B O M full coverage',*[checked[k] for k in 'BOM'])
assert sha(weights)==wanted
print('Main seeds verified via causal forward and per-seed multinomial sequence. Arms',len(checked),'poems',sum(checked.values()),'draws',sum(checked.values())*64,'mismatches 0')
print('SHA256 end',sha(weights),'REPLAY PASS')
sys.stdout.close(); sys.stdout=sys.__stdout__; print('See replay.txt')
evidence=Path('output.txt').read_text()
assert 'AUDIT PASS' in evidence
with Path('output.txt').open('a') as dest:
    if 'REPLAY PASS' not in evidence: dest.write('\nFull main-seed replay extension\n'+Path('replay.txt').read_text())
