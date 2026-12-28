"""Local consistency checks on artifacts. Does not evaluate the scientific interpretation."""
import hashlib, re, json
from pathlib import Path
log=Path('output.txt').read_text()
assert 'GATES PASS;' in log and 'SUPPLEMENT PASS' in log and 'POST HOC consistency PASS' in log
for f in 'PREREG.md SUPPLEMENT.md analyze.py supplement.py endings.py prefixes.jsonl tails-period.jsonl tails-question.jsonl'.split():
    assert hashlib.sha256(Path(f).read_bytes()).hexdigest() in log, f
assert repr(Path('poem.txt').read_text()) in log
assert len(Path('index_line.txt').read_text().splitlines())==1
brief=Path('brief.md').read_text(); assert brief.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D149')
assert all('\n## '+s+'\n' in brief for s in ('Verified','What it means','Open questions'))
fu=json.loads(Path('followups.json').read_text()); assert len(fu)<=2 and all(set(i)=={'title','goal'} for i in fu)
for f in ['brief.md','index_line.txt','followups.json']:
    s=Path(f).read_text(); nums=re.findall(r'[+-]?\d+(?:\.\d+)?',s); failures=[n for n in nums if n not in log]
    print(f,'numeric tokens',len(nums),'distinct',len(set(nums)),'not in output.txt',failures); assert not failures
    for a,b,c in re.findall(r'([+-]\d+\.\d+) \[([+-]\d+\.\d+), ([+-]\d+\.\d+)\]',s):
        assert f'{a} [{b}, {c}]' in log
assert '你唱了嗎。' in log and '你唱了呀。' in log
print('PASS structure, numeric receipts, interval strings, example pair, file identities and ritual poem')
