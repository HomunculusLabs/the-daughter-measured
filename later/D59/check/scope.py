"""Read-only documentary checks on the meaning of D59's control denominators."""
import sys
sys.dont_write_bytecode=True
import csv
import re
from collections import Counter
from pathlib import Path
from math import fsum
import json
from hashlib import sha256

root=Path.cwd()
assert root.name=='20261225-burn-D59-brief-v'
lane=root.parent
src=lane/'20261225-xmas-D59'
backup=(root/'replication.txt').read_text()
assert backup.endswith('REPLICATION COMPLETE\n')
def fingerprint(p): return sha256(p.read_bytes()).hexdigest()
Vfile=Path.home()/'Projects/daughter-eim1/weights/daughter-eim1/config.json'
D36=lane/'20261224-wave4-D36/displacement.tsv'
assert all(fingerprint(p) in backup for p in (Vfile,D36,src/'PREREG.md',src/'output.txt'))
V=set(json.loads(Vfile.read_text())['vocab'])
C={r['character']:int(r['training_count']) for r in csv.DictReader(D36.read_text().splitlines(),delimiter='\t')}
assert set(C)=={c for c in V if '一'<=c<='鿿'}
p=(src/'PREREG.md').read_text()
block=lambda lab:p.partition('```'+lab+'\n')[2].partition('\n```')[0]
target=block('passage')
control=[v.split('\n',1)[1] for v in block('controls').split('#')[1:]]
assert len(control)==20
han=lambda t: ''.join(ch for ch in t if '一'<=ch<='鿿')
known=lambda t: ''.join(ch for ch in han(t) if ch in C)
unknown=lambda t: len(han(t))-len(known(t))
with (root/'scope.txt').open('w',encoding='utf-8') as log:
    def report(*v):
        print(*v)
        print(*v,file=log)
    report('Scope audit only; not new D59 results. Same inputs as replication.txt.')
    report('The registered comparison uses',len(control),'purpose-written line-matched controls; OOV counts:')
    report('Target',unknown(target),'controls',*(unknown(c) for c in control))
    outrank=sum(unknown(c)<=unknown(target) for c in control)
    report('Control OOV <= target:',outrank,'of',len(control),'; even ranking by fewest OOV alone puts Hume first, without predictions. No exchangeability guarantee. This does not explain away L.')
    report('Control scored positions range',min(map(lambda t:len(known(t)),control)),'to',max(map(lambda t:len(known(t)),control)), 'target',len(known(target)))
    assert outrank==0
    est=0
    for group in ['corpus.txt','corpus-fresh.txt']:
        fn=lane/'20261224-wave2-D15'/group
        assert fingerprint(fn) in backup
        items=fn.read_text().splitlines()
        hs=[han(txt) for txt in items]
        k=len(known(target))
        prefix=[v[:k] for v in hs]
        report(group,'N',len(hs),'prefixes actually truncated',sum(len(v)>k for v in hs),'exactly target length',sum(len(v)==k for v in hs),'shorter',sum(len(v)<k for v in hs))
        rejected=lambda sets: [i+1+est for i,v in enumerate(sets) if any(C[c]<n for c,n in Counter(v).items())]
        report('Failing D15 seeds at registered cut (D36 training_count):',rejected(prefix),'; without the cut:',rejected(hs))
        est+=len(items)
    report('F(c) random lists use known Han only:',len(set(known(target))),'distinct of',len(set(han(target))),'Han types;',len(known(target)),'of',len(han(target)),'tokens.')
    report('The weighting is explicit in xmas-D59/analyze.py:162. Counts for D: registered calibration at 217–235, raw grid at 337–352. Layout choice and rank: 253–263. X3: 467–481.')
    report('Written protocol 78–82, 84–104, 116–130; deviation log 468 onward. Original grid correction recorded at 672–673, not a replacement of the registered test.')
    report('Conditional comparison only: D fell below the rank-implied level; it does not measure presence. L uses smoothed bias shares, not raw counts, and has no second known-positive passage for power.')
