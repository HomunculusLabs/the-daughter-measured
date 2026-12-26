"""File-only closeout of the D98-v verification log, after the experiments have completed."""
import sys
sys.dont_write_bytecode=True
from checks import *
report=Path('output.txt').read_text()
assert 'Traceback' not in report
for phrase in ('D98 receipt checks PASS','FULL NATURAL + COHORT AUDIT PASS','PAIRED AUDIT PASS','D98-v independent computations COMPLETE','SUPPLEMENT PASS','Original cached-vs-stock gate matched verbatim'):
    assert phrase in report,phrase
for name in ('brief.md','output.txt','index_line.txt','PREREG.md','circuit.py','natural.py','analyze.py','extra.py','EXPLORATORY.md'):
    assert sha(orig/name) in report
assert sha('PREREG.md') in report and sha('SUPPLEMENT.md') in report
verdict=json.loads(Path('VERDICT.json').read_text())
assert set(verdict)=={'verdict','notes'} and verdict['verdict']=='PASS' and isinstance(verdict['notes'],str) and verdict['notes'].strip()
assert not (here/'brief.md').exists()
assert 'A True U-N' in report and 'B False' in report and 'C lower bound >3 pp False' in report and 'D False' in report
v=next(s for s in log.splitlines() if s.startswith('VERDICT '));assert v=='VERDICT PARTIALLY SUPPORTED 1/4 A=True B=False C=False D=False limited_support=False'
print('Registered decision replayed:',v)
missing=[x for x in re.findall(r'[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?',verdict['notes']) if x not in report]
assert not missing,missing
print('VERDICT.json schema and numeric receipts PASS, SHA256',sha('VERDICT.json'))
print('VERIFIER',verdict['verdict'],verdict['notes'])
gate('CLOSEOUT');print('D98-v CLOSEOUT PASS')
