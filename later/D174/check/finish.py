"""Close the verification packet. Use campaign dpy."""
from pathlib import Path
import hashlib,re,csv,collections,json
assert Path.cwd().name=='20261227-burn-D174-v'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
log=Path('output.txt').read_text()
A=Path('../20261227-burn-D174')
for item in log.splitlines():
    if item.startswith('pin '):
        _,file,h=item.split();assert sha(Path(file))==h,(file,h)
for item in ['replay.py','reduce.py','illustration.py','PREREG.md']:
    assert sha(Path(item)) in log
for field in ['PASS full independent replay','PASS full reduction','PASS illustration and artifacts']:
    assert field in log
for p in ['templates.jsonl','trials.jsonl.gz','pair_means.tsv','blocks.tsv','intervals.tsv','poem.txt']:
    assert sha(Path(p))==sha(A/p)
with Path('target_slots.tsv').open() as f:
    rows=list(csv.DictReader(f,delimiter='\t'))
assert len(rows)==11008 and sha(Path('target_slots.tsv')) in log
for row in rows:
    other=list(map(int,row['all_slots_zero_based'].split(',')))
    assert len(other)==len(set(other))==int(row['copies']) and other==sorted(other)
    for slot in 'PQ': assert int(row[slot])==other[int(row['ordinal'+slot])-1]
main=[r for r in rows if r['kind']=='main' and r['far']=='0'];assert len(main)==4608 and sum(int(r['copies'])>2 for r in main)==4484
assert [int(rows[0][k]) for k in ['copies','P','Q','ordinalP','ordinalQ']]==[13,27,66,3,12]
assert len([s for s in log.splitlines() if 'best 盈 slot 76' in s])==4
brief=Path('brief.md').read_text();assert brief.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D174')
assert re.findall('^## (.+)$',brief,flags=re.M)==['Verified','What it means','Open questions','Verification']
assert '4484 of 4608' in brief and 'slot 27' in brief and 'Slot 76' in brief
assert len(Path('corrected_index_line.txt').read_text().splitlines())==1
follow=json.loads(Path('followups.json').read_text());assert len(follow)==1 and set(follow[0])=={'title','goal'}
verdict=json.loads(Path('VERDICT.json').read_text());assert set(verdict)=={'verdict','notes'} and verdict['verdict']=='FIX' and verdict['notes']
rx=r'(?<![\d.])[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?%?(?!\d|\.\d)'
for p in ['brief.md','corrected_index_line.txt','followups.json','AUDIT.md','VERDICT.json']:
    tok=re.findall(rx,Path(p).read_text());missing=[t for t in tok if t not in log]
    print(p,len(tok),'tokens; missing',missing); assert not missing
print('PASS corrected packet: original sources and weights unchanged, receipts present; verdict',verdict['verdict'])
