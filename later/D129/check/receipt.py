"""Join the two completed verifier logs and cross-check source and verdict receipts."""
from pathlib import Path
import hashlib, re, json
here=Path(__file__).resolve().parent
assert here==Path.cwd() and here.name=='20261227-burn-D129-v'
orig=here.with_name('20261227-burn-D129')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
model=Path('model3.log').read_text(); stats=Path('stats3.log').read_text()
assert model.endswith('MODEL AND DATA CHECKS PASS\n') and stats.endswith('STATISTICS AND RECEIPTS PASS\n')
assert 'Traceback' not in model+stats
assert '12 of 12 positive' in stats and 'NOT ESTABLISHED' in stats and 'unseen cross/unrelated 1.0026922 [0.9998133, 1.0055409]' in stats
if not __debug__: raise RuntimeError('run with Python checks enabled')
raw=(orig/'output.txt').read_text(); frozen=json.loads((orig/'measure.lock').read_text())
frozen.update({'brief.md':'cf8e8b8c7715e7d2f5d28f2101a0166ffb606c217fa754be777bfa84dec753e2','index_line.txt':'ec502b7d37118ff2f37a1aeb9e667b1609ab00006682229a4daba246e4dc03ec','followups.json':'39c0b8d1491b0671d8749e3f5afa9ab177a52c3c520b2a76007268c67b2bf263','check.py':'85271f5b70a70db07ca7b8f2093f43c1b9510183b2ee1ac7a24d47f0189aafc1','checks.txt':'46f47689b73f6f6fa55ae09817d1f95694a9267798cd7d228caccb79abe9e73f','DEVIATIONS.md':'0dcdd12a0ca5b9f3552ecc7519c64ad95373460e962b327ec22e9ebe24e8c7a2','measure.lock':'54ece2989c8bbaeee84adc6563adf0f7151217f28a84ae7b207414b91bec2613','output.txt':'b9061759cc4875c60c21657e0e48c6b1f70dca6ec96cadaa9736b2c5071a4ddf'})
for f in ('display.py','analyze.py','poem.txt'):
    frozen[f]=sha(orig/f); assert frozen[f] in raw and frozen[f] in model
assert frozen=={p.name:sha(p) for p in orig.iterdir()}
wt=sha(Path('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors'))
assert wt in model and wt in stats and wt in raw
for p in ('PREREG.md',): assert sha(here/p) in model and sha(here/p) in stats
hits=re.findall(r'stock generate\(\) equality (\d+)/(\d+) offsets (.+)',model)
assert len(hits)==2
ids=[]
for a,b,indices in hits:
    ids+=json.loads(indices); assert int(a)==int(b)==len(json.loads(indices))
assert len(set(ids))==len(ids)
measurements=int(re.search(r'INDEPENDENT FORWARD all (\d+)',model)[1])
occurrences=[tuple(map(int,m)) for m in re.findall(r'numeric occurrences (\d+)/(\d+)',stats)]
assert len(occurrences)==3 and all(a==b for a,b in occurrences)
count=sum(a for a,b in occurrences)
summary=f'''D129-v | Same-model verifier | PASS: original may be filed unchanged
All {count}/{count} numeric citations mapped and checked in context; {len(ids)}/{len(ids)} spread stock replays including the original set; {measurements:,} unpadded prefixes re-scored, full placebo panel included in the additional control replay. {len(frozen)}/{len(frozen)} D129 files match the initial receipts. Model SHA256 unchanged: {wt}

Protocol and scope:
The preregistration's on-disk chronology, hash trail from generation onward, frozen measurement manifest, saved assignments and registered votes agree. The sampler import adjustment keeps the pinned D81 Writer unchanged. The additional higher-precision and non-opening analyses are labeled post hoc, and do not determine the vote. Earlier overwritten output is not needed to reconstruct the registered estimates. The forecast of a sub-1.01 effect was wrong; it was not the preregistered rule for declaring transfer.

The verification recomputed the intervention from the weights (replace descriptor subvector before the input projection; compute the heads, MLPs and pointer separately; leave other occurrences and all copy labels alone). No imports from D129. All mass entries agree with the stored readouts. Recount uses the verified masses, direct row resampling and cross-products. Seen-only averages of log gains are restricted to pages with both groups present; pooling masses is a separate check. The readout power check detects the stipulated shift, not a learned rhyme rule. The same-family edit is small, but there are also norm-matched shifts and coherent controls. The latter are a diagnostic rank, not a randomization test.

The matched analysis is conditional on the selected blocks. It finds a small raw end premium but misses the required unseen comparison with the unrelated control; ordinary resampling imprecision does not rescue the conjunction in either the longer original check or my fresh draws. NOT ESTABLISHED is appropriate, not evidence that the premium is exactly absent. Slots are retrospective; the measured effect is on relative family probabilities, not realized endings, end timing, general rhyming or the cause of D81's association. The proposed follow-up is a question, and its row-asymmetry premise agrees with the absolute mass changes.

Verifier execution notes:
'''
files=('verify.py','recount.py','model3.log','stats3.log','PREREG.md','EXECUTION.md','receipt.py')
report=summary+Path('EXECUTION.md').read_text()+'\nMeasurement log:\n'+model+'\nStatistics log:\n'+stats+'\nVerifier SHA256:\n'+''.join(f'{sha(here/name)} {name}\n' for name in files)+'D129-v complete: PASS\n'
Path('output.txt').write_text(report)
print(summary.split('\n\n')[0]); print('Receipt SHA256',sha(here/'output.txt'))
