"""Filing verification, rerun after audit.py. Does not alter source files."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path as P
import csv,hashlib,json,re,math,statistics
from collections import Counter
D=P('../20261227-burn-D111')
T=P('verified_artifacts')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def text(p):return p.read_text()
part='\nD111-v filing receipts | source 20261227-burn-D111 | check 20261227-burn-D111-v\n'
original=text(D/'output.txt'); main=text(P('output.txt')).split(part)[0]
assert sha(D/'output.txt') in main and sha(P('PREREG.md')) in main
log=[]
def emit(*args):log.append(' '.join(map(str,args)))
# Historical sizing values used in preregistration and power planning, directly from the previous ledger.
with P('../20261225-burn-D34-reread/comparison.tsv').open() as f:
    old=[r for r in csv.DictReader(f,delimiter='\t') if r['sheet']=='1']
assert len(old)==120
hist=sum(r['Astra_choice']=='CUT' for r in old)
discord=sum((r['Astra_CUT']=='2')!=(r['Astra_ON']=='2') for r in old)
assert (hist,discord)==(65,38)
emit('D34-reread prior sheet 1 CUT wins',f'{hist}/{len(old)}','discordant top ratings',f'{discord}/{len(old)}')
# Extra descriptive lines in source output; all central calculations already in audit.py.
with (D/'joined.tsv').open() as f: rows=list(csv.DictReader(f,delimiter='\t'))
for f in 'RV':
    rr=[r for r in rows if r['fmt']==f]; n=len(rr)
    if f=='R':
        average=statistics.mean(len(r[k]) for r in rr for k in ('ontext','cuttext'));assert f'R mean displayed across arms {average:.4f}' in original
        emit('R mean displayed across arms',f'{average:.4f}')
    slash=sum(r['ontext'].count('/')!=r['cuttext'].count('/') for r in rr)
    assert f'{f} different slash counts within pair {slash}' in original
    ls=[r for r in rr if r['basis']=='l'];k=sum(int(r['correct']) for r in ls);ties=sum(r['lon']==r['lcut'] for r in ls)
    assert f'{f} cited length: correct {k}/{len(ls)}' in original
    emit(f,'different slash counts within pair',slash,'cited length correct',f'{k}/{len(ls)}','including',ties,'length ties')
    assert len(rr)==192 and all(len(r['ontext'])==len(r['cuttext'])==73 for r in rr if f=='V')
# Sealed data remain exactly the same; stage copies so that the filing bundle is unambiguous.
files=['candidates.jsonl','key.json','joined.tsv','poem.txt','followups.json']
for nm in files:
    src=D/nm; dst=T/nm
    if nm=='key.json':assert sha(src)==json.loads(text(D/'generation.lock'))['hash'][nm]
    else:assert sha(src) in main
    if not dst.exists():
        with dst.open('xb') as stream: stream.write(src.read_bytes())
    assert not dst.is_symlink() and dst.read_bytes()==src.read_bytes()
    emit('Byte-identical verified companion',nm,sha(dst))
emit('Corrected scope note',T/'NOTES.md',sha(T/'NOTES.md'))
emit('Reporting correction only. Original ratings and original registered P3 and identification results retained. Page-level ordering unverified; no evidence of early identification disclosure.')
for path in (P('brief.md'),P('corrected_index_line.txt')):
    doc=text(path)
    if path.suffix=='.md':
        assert doc.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D111')
        assert re.findall('^## (.*)$',doc,re.M)==['Verified','What it means','Open questions','Verification']
        for q in ('風聲。','風聲。我們的花。我'):
            assert q in doc and q in original and q in main
    else:assert len(doc.splitlines())==1
    nums=re.findall(r'[+\-]?\d+(?:\.\d+)?(?:/\d+)?%?',doc)
    for nm,src in [('source',original),('verifier',main)]:
        missing=[t for t in nums if t not in src];assert not missing,(path,nm,missing)
    emit(path,sha(path),'all',len(nums),'numeric tokens present in original and verifier outputs; structure OK.')
if P('VERDICT.json').is_file():
    v=json.loads(text(P('VERDICT.json')));assert set(v)=={'verdict','notes'} and v['verdict']=='FIX' and v['notes']
    assert not [t for t in re.findall(r'[+\-]?\d+(?:\.\d+)?(?:/\d+)?%?',v['notes']) if t not in main]
    emit('VERDICT.json FIX schema and numbers OK',sha(P('VERDICT.json')))
for path in ['replay.py','audit.py','receipts.py']:emit('verifier code',path,sha(P(path)))
weights=P('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')
assert sha(weights) in original and sha(weights) in main
emit('Weights unchanged',sha(weights))
extra=part+'\n'.join(log)+'\n';P('output.txt').write_text(main+extra);print(extra,end='')
