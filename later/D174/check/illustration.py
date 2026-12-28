"""Audit the meaning of 'first' and 'second' on the illustration; not a new decision rule. Run via dpy."""
import sys
sys.dont_write_bytecode=True
from replay import A,F,OUT,sha,log,load,tsv,when
import csv,json,torch,os,gzip,shutil,hashlib
from pathlib import Path
assert 'PASS full reduction' in OUT.read_text()
start=sha(F); assert start in OUT.read_text()
try:m=load(threads=1)
except Exception as e:log('blocked:',repr(e));raise
assert torch.get_num_threads()==1 and os.nice(0)>=15
log('Illustration and artifact check',when(),sha(Path(__file__)))
# Validate not just the subgroup size but each metadata flag against stock rows.
for r in tsv('pair_means.tsv'):
    a,b=int(r['cue1']),int(r['cue2'])
    for key,n in [('sameTags',96),('sameCard',128)]:
        d=m.W['descriptors'][:n]
        assert int(r[key])==int(torch.equal(d[:,a],d[:,b]))
log('Pair flags match stock, all rows; each tag-identical non-twin differs in sound rows.')
log('Panels have marginal 95% intervals; approximate 80% detectable gap from 2.802 times bootstrap SE only.')
# Construct a one-row-per-real-pair-page map separating target locations from additional occurrences.
with gzip.open(A/'trials.jsonl.gz','rt') as fp, Path('target_slots.tsv').open('w') as out:
    writer=csv.writer(out,delimiter='\t',lineterminator='\n');writer.writerow(['kind','block','far','trade','template','cueA','cueB','follower','P','Q','ordinalP','ordinalQ','copies','all_slots_zero_based'])
    count=0
    for line in fp:
        r=json.loads(line)
        if count==0:anchor=r
        for i,(x,(p,q,_,__)) in enumerate(zip(r['prefix_plus_ABCD'],r['cols'],strict=True)):
            prev=x[:-4];same=[j for j,ch in enumerate(prev) if ch==prev[p]]
            writer.writerow([r['kind'],r['block'],r['far'],r['trade'],i,*x[-4:-2],m.vocab[prev[p]],p,q,same.index(p)+1,same.index(q)+1,len(same),','.join(map(str,same))]);count+=1
assert count==11008
log('target_slots.tsv: rows',count,'hash',sha(Path('target_slots.tsv')))
pre=anchor['prefix_plus_ABCD'][0];p,q=anchor['cols'][0][:2];prev=pre[:-4];same=[i for i,c in enumerate(prev) if c==prev[p]]
assert m.vocab[prev[p]]=='盈' and len(same)==13 and same.index(p)==2 and same.index(q)==11
log('Only compare zero-based',p,q,'(third and twelfth of',len(same),'盈); first two are',same[0],same[1])
# Stock code with the first half of the pointer key zeroed in memory. No pooling of copy mass by character.
m.W['pointer.k']=m.W['pointer.k'].clone();m.W['pointer.k'][:64].zero_()
with torch.inference_mode():
    for h in range(2):
        if h:prev[p-1],prev[q-1]=prev[q-1],prev[p-1]
        for j,end in enumerate(pre[-4:-2]):
            cache={};m.forward(torch.tensor([prev+[end]]),cache)
            scores=cache['copy'][0,-1].log()
            gap=float(scores[p]-scores[q]);assert abs(gap-anchor['d']['off'][0][h][j])<1e-9
            rivals=scores[same];ranks=[1+int((rivals>scores[u]).sum()) for u in (p,q)]
            log('illustration history',h,'ending',m.vocab[end],'P-Q %+.6f'%gap,'ranks of P,Q within 盈',ranks,'best 盈 slot',same[int(rivals.argmax())])
# Unchanged experimental artifacts for the corrected filing packet. Do not replace the author's sources.
for f in ['templates.jsonl','trials.jsonl.gz','blocks.tsv','intervals.tsv','pair_means.tsv','poem.txt']:
    source=A/f;dest=Path(f)
    assert (f'pin {source} '+sha(source)) in OUT.read_text()
    if not dest.exists():shutil.copyfile(source,dest)
    assert sha(source)==sha(dest);log('filing copy unchanged',f,sha(dest))
assert sha(F)==start
log('PASS illustration and artifacts; weight unchanged',sha(F))
