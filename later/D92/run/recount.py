"""D92: separate string-based census plus non-verdict secondary tables (see EXTRA.md).
Run after report.py, via dpy. No evaluation of weights; only existing files in this run.
"""
from pathlib import Path
import gzip, collections, hashlib, io, json, math, random, re
from contextlib import redirect_stdout

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
for s in Path('lock.txt').read_text().splitlines():
    h,p=s.split();assert h==sha(p)
marker='G. Secondary only (EXTRA.md, post-sheet and before unblinding)'
output=Path('output.txt').read_text().split('\n'+marker)[0]
assert 'D92 ' in output and 'SHA256 after' in output
O='何亦未之與此若猶而兮於者'; M='那呢啊就沒吧個很啦哪怎嘛'; U='與此若而於者'
assert 'OUT '+U+' '+M in output
counts=collections.defaultdict(collections.Counter); sample=collections.defaultdict(collections.Counter)
poemhits=collections.defaultdict(collections.Counter); arm_n=collections.Counter(); seen=set(); focus={}
with gzip.open('corpus.jsonl.gz','rt',encoding='utf8') as f:
    for row in f:
        a,s,t=json.loads(row)
        assert (a,s) not in seen and s==92000001+arm_n[a] and len(t)==65 and t.startswith('~')
        seen.add((a,s)); arm_n[a]+=1
        counts[a].update(t[1:]);
        if s<92000001+192: sample[a].update(t[1:])
        if a in ('B','O','M'):
            focus[a,s]=t
            chars=set(t[1:]);
            for group in [O,M,U]:poemhits[a][group]+=not chars.isdisjoint(group)
assert len(arm_n)==163
for a in 'BOM':assert arm_n[a]==1536

def total(c,g):return sum(c[x] for x in g)
def diff(c,k=''):
    x,y=c[k+'O'],c[k+'M'];r=lambda z:(total(z,O)+.5)/(total(z,M)+.5)
    return math.log(r(x)/r(y))
for a in 'BOM':
    assert f'{a} OLD={total(counts[a],O)}.000 NEW={total(counts[a],M)}.000' in output
assert f'free D03: D={diff(counts):+.4f}' in output
assert f'free192 D03: D={diff(sample):+.4f}' in output
cs=Path('controls.tsv').read_text().splitlines()[1:]
assert len(cs)==79
for row in cs:
    k,d,fval,gval,*_=row.split('\t')
    assert abs(float(gval)-diff(sample,'' if k=='PC1' else k))<1e-7
for family in 'IG':
    keys=[family+str(i).zfill(2) for i in range(39)]
    n=sum(abs(diff(sample,k))>=diff(sample) for k in keys)
    line=next(x for x in output.splitlines() if x.startswith('free192 vs '+family+':'))
    assert f'>= {n}/39' in line

labels=Path('ratings.tsv').read_text().splitlines()[1:];assert len(labels)==396
sense=''.join(Path('sense.txt').read_text().split()); old=''.join(Path('old.txt').read_text().split())
sheet=Path('sheet.txt').read_text().splitlines()
seen_seeds=set(); book=collections.defaultdict(list)
for j,x in enumerate(labels):
    l,block,a,seed,z,y,excerpt=x.split('\t'); seed=int(seed)
    assert int(l)==j+1 and z==sense[j] and y==old[j] and sheet[j]==excerpt
    assert seed not in seen_seeds; seen_seeds.add(seed)
    t=focus['B' if a=='X' else a,seed].replace('\n','⏎')
    if a=='X':assert sorted(t[:len(excerpt)])==sorted(excerpt)
    else:assert t.startswith(excerpt)
    book[a].append((int(block),int(z),int(y)))
for a,entries in book.items():
    n=len(entries); good=sum(z==2 for _,z,y in entries); literary=sum(y for _,z,y in entries)
    assert f'good {good}/{n}=' in output and f'old {literary}/{n}=' in output
    assert n==(36 if a=='X' else 120)

def diagnostics():
    print(marker)
    print('EXTRA.md SHA256',sha('EXTRA.md'))
    print('Raw string census checks PASS: all',len(seen),'poems,',len(arm_n),'arms; free O/B/M totals, all 78 free direction spans and tails; 396 independent seed IDs, ratings, labels and excerpts reconciled.')
    for a in 'OBM':
        x=poemhits[a]; u=total(counts[a],U)
        print(f'{a} at least one per page: old {x[O]}/1536, new {x[M]}/1536, OUT-old {x[U]}/1536; OUT-old tokens {u} or {u*1000/(1536*64):.3f}/1000')
    for name,g in [('D03',O),('OUT',U)]:
        r=lambda a:(poemhits[a][g]+.5)/(poemhits[a][M]+.5)
        print('At most one hit per list per poem:',name,'O:M ratio %.3f'%(r('O')/r('M')))
    print('Joint old AND intelligible shares of ALL rated openings (not conditioned on post-treatment scores):')
    for a in 'OBMX':
        n=len(book[a]);
        print(a,'old AND good',f'{sum(y and z==2 for b,z,y in book[a])}/{n}', 'old AND at least gist', f'{sum(y and z>=1 for b,z,y in book[a])}/{n}')
    for q in [2,1]:
        def p(a,b):return sum(y and z>=q for j,z,y in book[a] if j==b)/10
        vals=[p('O',j)-p('M',j) for j in range(1,13)]; rng=random.Random(92054)
        t=sorted(sum(rng.choices(vals,k=12))/12 for _ in range(3000))
        print(f'Joint old AND sense >= {q}, O-M = {sum(vals)/12:+.4f}, block bootstrap [{t[75]:+.4f}, {t[2924]:+.4f}]')
    print('First old AND good per arm, if any (by masked sheet order; selected for illustration only, ⏎=line break):')
    for arm in 'OBM':
        hit=next((row for row in labels if row.split('\t')[2]==arm and row.split('\t')[4:6]==['2','1']), 'none')
        print(arm,hit)
    print('End of supplemental checks. No weights read by recount.py.')
stream=io.StringIO()
with redirect_stdout(stream):diagnostics()
Path('output.txt').write_text(output.rstrip('\n')+'\n\n'+stream.getvalue())
print('Recount PASS, supplemental results appended.')
