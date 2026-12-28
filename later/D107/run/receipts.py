"""D107 artifact and literal-numeral gates; run with 20261227/dpy receipts.py."""
import sys
sys.dont_write_bytecode=True
import re,json
from pathlib import Path
from fresh import check,sha
check('receipt')
for path in ['brief.md','PREREG.md','analyze.py','output.txt','index_line.txt','poem.txt','fresh.py','inference.py','EXPLORATORY.md','diagnostic.py','followups.json']:
    f=Path(path); assert f.is_file() and f.stat().st_size>0
    print(f,sha(f))
out=Path('output.txt').read_text()
assert 'GATE anchor PASS' in out and 'END D107 PASS' in out and 'supplemental calculations complete' in out
assert 'D107 VERDICT PARTIAL' in out
assert Path('brief.md').read_text().startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# ')
assert re.findall(r'^## (.*)$',Path('brief.md').read_text(),re.M)==['Verified','What it means','Open questions']
assert len(Path('index_line.txt').read_text().splitlines())==1
follow=json.loads(Path('followups.json').read_text()); assert isinstance(follow,list) and len(follow)<=2 and all(set(item)=={'title','goal'} for item in follow)
for file in ['brief.md','index_line.txt','followups.json']:
    text=Path(file).read_text(); nums=re.findall(r'(?<![\d.])-?\d+(?:\.\d+)?%?',text)
    missing=[x for x in nums if not re.search(r'(?<!\d)'+re.escape(x)+r'(?!\d)',out)]
    print(file,'numeric occurrences',len(nums),'missing from output.txt',missing)
    assert not missing
for p in ['fit.tsv.gz','test.tsv.gz','matched.tsv.gz','prefixes.txt.gz','poem.txt','EXPLORATORY.md','PREREG.md']:
    assert sha(Path(p)) in out
print('PASS presence, structure, pinned hashes and literal number receipts')
