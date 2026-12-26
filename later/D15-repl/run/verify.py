"""Receipt checks only (no model import). Run with dpy verify.py after filing the local draft."""
from pathlib import Path
import gzip
import hashlib
import re
from collections import Counter
from itertools import pairwise


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


out = Path('output.txt').read_text()
brief = Path('brief.md').read_text()
index = Path('index_line.txt').read_text()
assert len(index.strip().splitlines()) == 1
assert brief.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# ')
assert re.findall('^## (.*)$',brief,re.M)==['Verified','What it means','Open questions']
assert 'Traceback' not in out and 'ANCHOR PASS' in out
assert 'GATE weights and PREREG unchanged' in out
verdict = re.search(r'^VERDICT (\w+)',out,re.M)[1]
assert verdict in ('REPLICATED','PARTIALLY','FAILED') and verdict in brief and verdict in index
for p in ['PREREG.md','analyze.py','sampler.py','probe.py','measures.py','poem.txt']:
    assert sha(Path(p).read_bytes()) in out, p
root = Path('../20261224-wave2-D15')
for p in ['pinyin.tsv','corpus.txt','corpus-fresh.txt']:
    assert sha((root/p).read_bytes()) in out, p
weights = Path('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')
assert out.count(sha(weights.read_bytes())) == 2
assert out.count(sha(Path('PREREG.md').read_bytes())) >= 2
print('Format, program and input digests, run gates and verdict OK')

# An independent grouping for the fixed readings: group by typed pinyin suffix.
# Explicitly handle zero initials, palatal-u and the tongue-tip vowels first.
raw = gzip.decompress(Path('fresh.txt.gz').read_bytes())
assert sha(raw) in out
poems = raw.decode().splitlines()
assert len(poems)==9600 and all(len(p)==81 and p[0]=='~' for p in poems)
mapping = {}
for row in (root/'pinyin.tsv').read_text().splitlines()[1:]:
    char, py, _ = row.split('\t')
    base = py[:-1]
    fin = re.sub('^[bcdfghjklmnpqrstwxyz]h?', '', base)
    if base in 'zhi chi shi ri zi ci si'.split():
        cls = 'apical'
    elif base in ['wu','yu']:
        cls = {'wu':'u','yu':'v'}[base]
    elif base.startswith(('ju','qu','xu')) and base.endswith('u'):
        cls = 'v'
    elif base=='ye' or base.endswith(('ie','ue')):
        cls = 'ie'
    else:
        cls = next(k for k in ['ang','ong','eng','ing','an','en','in','un','er','ai','ei','ui','ou','iu','ao','i','o','e','a','u','v'] if fin.endswith(k))
        cls = {'ing':'eng','in':'en','un':'en','ui':'ei','iu':'ou'}.get(cls,cls)
    mapping[char] = cls
assert len(mapping)==376 and len(set(mapping.values()))==18
hits, raw_n, raw_same, kept = 0, 0, 0, 0
x,y = Counter(),Counter()
for poem in poems:
    used=set()
    pieces = poem.replace(' ','').replace('，','').split('~')
    for k, stanza in enumerate(pieces):
        # Count only lines with a right-edge delimiter. ~ is added back on closed stanzas.
        lines = re.findall('([^。？！⏎~])[。？！⏎~]', stanza+('~' if k+1<len(pieces) else ''))
        for a,b in pairwise(lines):
            raw_n += 1
            if a==b:
                raw_same += 1
            elif (a,b) not in used and (b,a) not in used:
                used.add((a,b))
                kept += 1
                x[a]+=1
                y[b]+=1
                hits += (mapping[a]==mapping[b])
inner = sum(x[a]*y[a] for a in x)
cross = sum(x[a]*y[b] for a in x for b in y if a!=b and mapping[a]==mapping[b])
expect = cross / (kept**2-inner)
for token in [f'identical {raw_same}/{raw_n}', f'raw={raw_n} kept={kept}',
              f'observed hits={hits}/{kept} expected={kept*expect:.3f}',
              f'D15 pooled tilt = {hits/kept/expect:.6f}']:
    print('independent recount:',token)
    assert token in out, token
for text, label in [(brief,'brief'),(index,'index')]:
    numbers = re.findall(r'[+−-]?\d+(?:,\d{3})*(?:\.\d+)?(?:e[+-]?\d+)?%?',text)
    # A hyphen in a range, run id or word is punctuation, not a new negative number.
    missing = [q for q in numbers if q not in out and not (q.startswith('-') and q[1:] in out)]
    print(label,'numeric tokens',len(numbers),'not found:',missing)
    assert not missing
print('All receipt checks passed.')
