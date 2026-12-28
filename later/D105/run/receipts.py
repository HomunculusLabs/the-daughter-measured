"""Local receipt tests, no model calls. dpy receipts.py after the reports are written."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import json,hashlib,re,csv,gzip,itertools as it,statistics

def sha(path):
    with open(path,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def read(path): return Path(path).read_text(encoding='utf8')

log=read('output.txt'); brief=read('brief.md'); line=read('index_line.txt')
assert brief.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D105')
assert all('\n## '+s+'\n' in brief for s in ['Verified','What it means','Open questions'])
assert len(line.strip().splitlines())==1 and 'PARTIALLY SUPPORTED' in line
assert 1<=len(json.loads(read('followups.json')))<=2
for f in ('PREREG.md','analyze.py','explore.py','poem.txt','panel.jsonl','support.tsv','scores.tsv.gz','paths.tsv.gz','distances.tsv.gz'):
    assert sha(f) in log,f
assert 'GATE pinned hashes and numerical checks PASS; complete' in log
assert 'G1 replication, G2 survival, G3 common action shift: [True, True, False] 2/3 PARTIALLY SUPPORTED' in log
for f in ('brief.md','index_line.txt','followups.json'):
    tokens=re.findall(r'D\d+|[+-]?\d+(?:\.\d+)?(?:/\d+)?%?',read(f))
    missing=[x for x in tokens if x not in log]
    print(f,len(tokens),'numeric mentions, missing:',missing)
    assert not missing
for text in ('我想你。','我想你來。','想你的聲音。','我想唱你名字。','我不想叫了。','想起來了。'):
    assert text in log.replace('【想】','想')
print('format, named examples, numbers and local hashes PASS')

# Reconstruct fixed panel rankings from the saved pairwise distances without torch.
M='不沒別也還又只真再都就很曾總更'; neg=M[:3]
def rank(m,panel):
    def evaluate(group):
        others=[c for c in panel if c not in group]
        def avg(pairs): return statistics.fmean(m[a,b] for a,b in pairs)
        x=avg(it.product(group,others)); w1=avg(it.combinations(group,2)); w2=avg(it.combinations(others,2))
        return x-(w1+w2)/2
    s=evaluate(neg); r=sum(evaluate(t)>=s for t in it.combinations(panel,3))
    return f'{s:+.6f}',str(r)+'/84'

passes=0
with gzip.open('distances.tsv.gz','rt',encoding='utf8') as f:
    reader=csv.reader(f,delimiter='\t'); fields=next(reader)[3:]
    assert fields==[''.join(x) for x in it.combinations(M,2)]
    for (frame,variant),data in it.groupby(reader,key=lambda r:tuple(r[:2])):
        rows=list(data); assert [int(row[2]) for row in rows]==list(range(512))
        m={}
        for (u,v),vals in zip(fields,list(zip(*rows))[3:]):
            m[u,v]=m[v,u]=statistics.fmean(map(float,vals))
        for key,panel in [('C',M[:9]),('B',neg+M[9:])]:
            score,r=rank(m,panel)
            keystring='rank '+frame+' '+variant.replace('-',' ')+' '+key+' score='+score+' '+r+' margins'
            assert keystring in log,keystring
            passes+=1
assert passes==36
print(passes,'full / Han / Q rankings and scores reconstructed from saved distances PASS')

# Check the displayed table, including the separate frames and unweighted means.
vals={}
with gzip.open('scores.tsv.gz','rt',encoding='utf8') as f:
    for t in csv.DictReader(f,delimiter='\t'):
        if t['mode']=='stock' and t['frame'].startswith('想'):
            p,a,q=map(float,(t['P'],t['A'],t['Q']))
            assert abs(q-a/(p+a))<1e-12
            vals.setdefault((t['frame'],t['slot']),[]).append((p,a,q))
assert len(vals)==48 and {len(r) for r in vals.values()}=={1024}
for key,slot in [('Nothing','∅'),('不','不'),('沒','沒'),('別','別'),('Trio',neg),('C',M[3:9]),('B',M[9:])]:
    out=[]
    for frame,idx in [('想',0),('想',1),('想',2),('想要',2),('想起',2)]:
        out.append(f'{statistics.fmean(t[idx] for c in slot for t in vals[frame,c]):.2%}')
    row='| '+' | '.join([key]+out)+' |'
    assert row in brief,row
print('all table cells reproduced from saved per-prompt scores PASS')
print('D105 local receipt tests PASS; not a peer review.')
