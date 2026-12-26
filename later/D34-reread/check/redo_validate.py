"""Read-only check of required schema, quoted numeric receipts and frozen evidence."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import re,json
from redo_join import sha,NEW,W,HASH
v=json.loads(Path('VERDICT.json').read_text()); out=Path('output.txt').read_text()
assert set(v)=={'verdict','notes'} and v['verdict'] in ('PASS','FIX','FAIL') and type(v['notes']) is str and v['notes']
assert v['verdict']=='PASS' and out.endswith('VERIFICATION checks PASS\n')
nums=re.findall(r'\d+/\d+|[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?%?',v['notes'])
assert all(x in out for x in nums),[x for x in nums if x not in out]
for f in ['PREREG.md','brief.md','index_line.txt','output.txt','comparison.tsv','key.json','book.txt','grades.lock','guesses.lock','make.lock']:
    assert f'input hash {f} {sha(NEW/f)}' in out
assert sha(W)==HASH and 'Weights end '+HASH in out
assert sha('PREREG.md') in out and sha('REDO-NOTES.md') in out
assert not Path('brief.md').exists() and not Path('corrected_index_line.txt').exists()
print('PASS valid verdict schema; numeric tokens in notes all receipted; plan, target, locks and weight digests unchanged.')
print('Deliverable:',Path('VERDICT.json').resolve());print('Evidence:',Path('output.txt').resolve())
