"""Receipt check for the local run. Not an independent research review."""
import sys,csv,math
sys.dont_write_bytecode=True
from design import *
assert sha(WEIGHT)==WH and sha('PREREG.md')==PRE
out=P('output.txt').read_text()
assert out.startswith(P('registered/output.txt').read_text())
for lock in ('freeze.lock','generation.lock','answers.lock'):check(lock)
for k in '123':
    for p,h in read(f'cpu{k}/reader.lock')['files'].items(): assert sha(p)==h
for f in ('PREREG.md','analyze.py','brief.md','output.txt','index_line.txt','poem.txt'):
    assert P(f).stat().st_size>0
assert len(P('index_line.txt').read_text().strip().splitlines())==1
b=P('brief.md').read_text(); assert b.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D183')
for h in ['Verified','What it means','Open questions']:assert '\n## '+h+'\n' in b
for f in ['brief.md','index_line.txt']:
    text=P(f).read_text()
    nums=re.findall(r'[+\-]?\d+(?:\.\d+)?(?:/\d+)?%?',text)
    missing=[s for s in nums if s not in out]
    print(f,len(nums),'numeric tokens; missing:',missing); assert not missing
    for t in re.findall(r'`([^`]*[\u4e00-\u9fff]+[^`]*)`',text):assert t in out,t
print('All number tokens and Chinese illustrations in receipt.')
with open('joined.tsv') as z: table=list(csv.DictReader(z,delimiter='\t'))
assert len(set(t['seed'] for t in table))==len(table)==N
for f in 'SEF':
    assert len(set((t[f+'_session'],t[f+'_row']) for t in table))==N
    assert sum(t[f+'_pick']==t[f+'_side'] for t in table)==sum(int(t[f+'_hit']) for t in table)
for t in table:
    assert {t[f+'_session'] for f in 'SEF'}==set('123')
    if t['eye_hit']: assert int(t['eye_hit'])==int(t['eye_side']==t['eye_pick'])
    assert sum([t['short_on']!=t['short_cut']])==int(t['B_margin']!='0')
for f in 'SEFBX':
    hits=sum(int(t[f+'_hit']) for t in table)
    assert f'{f} {hits}/{N} = {hits/N:.2%}' in out
for pair in ('ES','FE','FS','SB','EB','FB'):
    x,y=pair; d=[int(t[x+'_hit'])-int(t[y+'_hit']) for t in table]; m=sum(abs(a) for a in d)
    assert f'{x} minus {y}: first-only {d.count(1)}, second-only {d.count(-1)}, discordant {m}; {100*sum(d)/N:+.2f} pp' in out
    p=min(1,math.fsum(math.comb(m,i)/(1<<m) for i in range(m+1) if abs(2*i-m)>=abs(sum(d))))
    assert 'raw p=%.8g'%p in out
assert len([t for t in table if t['eye_hit']])==192
print('Structure, locked inputs, row counts, paired contrasts and raw exact probabilities match. Weight SHA256',sha(WEIGHT))
print('output.txt SHA256',sha('output.txt'))
