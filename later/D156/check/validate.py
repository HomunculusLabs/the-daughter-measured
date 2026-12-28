import sys
sys.dont_write_bytecode=True
from common_v import *
guard()
v=json.loads(Path('VERDICT.json').read_text());assert set(v)=={'verdict','notes'} and v['verdict']=='PASS' and isinstance(v['notes'],str)
o=Path('output.txt').read_text();assert 'COMPLETE output.txt' in o and Path('AUDIT.md').read_text() in o
assert all(t in o for t in re.findall(r'\d+(?:\.\d+)?',v['notes']))
assert all(sha(home/n) in o for n in ['PREREG.md','AUDIT.md','gate.txt','replay.txt','refit.txt','inference.txt','numeric.txt','crosswalk.txt'])
assert all(sha(A/n) in o for n in ['PREREG.md','brief.md','index_line.txt','followups.json','observed.json','output.txt','predictions.tsv','witness.tsv','worlds.tsv','poem.txt','simulate.py','analyze.py','scatter.cpp'])
print('Validated VERDICT.json:',v['verdict'],'and report receipts. Original hashes intact.')
print(home/'VERDICT.json'); print('output.txt',sha(home/'output.txt'))
