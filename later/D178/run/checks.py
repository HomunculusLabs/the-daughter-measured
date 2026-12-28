"""Independent tabulation/checks on existing data only. No launch, no hypothetical reader votes."""
import sys
sys.dont_write_bytecode=True
import csv, collections, itertools, json, math, statistics, re, hashlib
from pathlib import Path
from fractions import Fraction

def json_file(p): return json.loads(Path(p).read_text())
def table(p):
    with Path(p).open() as f: return list(csv.DictReader(f,delimiter='\t'))
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert __debug__ and Path.cwd()==Path(__file__).resolve().parent
old=Path('../20261227-burn-D108-v')
q=table(old/'ledger.tsv'); assert len(q)==960
raw={}
for row in q:
    if row['calibration']!='U':continue
    key=(row['seed'],row['arm']); typ=row['book'][0]; d=raw.setdefault(key,{})
    assert typ not in d
    d[typ]=int(row['grade']); d[typ+'_session']=row['book'][1]; d[typ+'_side']=row['side']
assert len(raw)==240
historical=table('historical.tsv'); assert len(historical)==len(raw)
for row in historical:
    d=raw[row['seed'],row['arm']]
    assert (d['S'],d['P'],d['P_side'],d['P_session'],d['S_session'])==(int(row['alone']),int(row['pair_choice']),row['paired_side'],row['paired_book'],row['singleton_book'])
    assert int(row['delta_zero'])==int(d['P']==0)-int(d['S']==0)
for arm in ['both','OFF','ON']:
    tab=collections.Counter((r['S'],r['P']) for (_,a),r in raw.items() if arm in ('both',a))
    print('Recount',arm,'S by P (0,1,2):',[[tab[i,j] for j in range(3)] for i in range(3)])
seeds=sorted(set(s for s,a in raw)); assert len(seeds)==120
both=collections.Counter(tuple(sum(raw[s,a][j]==0 for a in ('ON','OFF')) for j in ('S','P')) for s in seeds)
print('Recount number broken per seed: S rows and P columns 0,1,2',[[both[i,j] for j in range(3)] for i in range(3)])
# Independent exact check: group equal change scores and use products of binomial coefficients.
def diff(d): return int(d['S']>0)-int(d['P']>0)
parts=collections.defaultdict(collections.Counter); statistic=0
for s in seeds:
    x,y=raw[s,'ON'],raw[s,'OFF']; v=diff(x)-diff(y)
    statistic += v if x['P_side']=='A' else -v
    parts[x['P_session'],x['S_session']][v]+=1
pool={0:1}
for c in parts.values():
    hist=collections.Counter()
    for counts in itertools.product(*(range(n+1) for n in c.values())):
        if sum(counts)!=15: continue
        weight=math.prod(math.comb(n,k) for n,k in zip(c.values(),counts))
        val=sum((2*k-n)*val for (val,n),k in zip(c.items(),counts))
        hist[val]+=weight
    assert sum(hist.values())==math.comb(30,15)
    nextpool=collections.Counter()
    for x,n in pool.items():
        for y,m in hist.items(): nextpool[x+y]+=n*m
    pool=nextpool
extreme=sum(count for z,count in pool.items() if abs(z)>=abs(statistic)); space=sum(pool.values())
print('independent exact calculation: numerator of point difference',statistic,'tail',extreme,'of',space,'p',extreme/space)
out=Path('output.txt').read_text()
assert f'{statistic}/120' in out and f'({extreme}/{space})' in out and f'p={extreme/space:.6f}' in out
for s in seeds: assert raw[s,'ON']['S_session']!=raw[s,'OFF']['S_session']
# Recover fresh exposure by blind text hash instead of the key's per-book seed/arm mapping.
text=json_file('texts.json'); reverse={v:(s,a) for s,d in text.items() for a,v in d.items()}
assert len(reverse)==240 and set(text).isdisjoint(seeds)
k=json_file('key.json'); seen=collections.defaultdict(collections.Counter); match=collections.defaultdict(list); missing=0
for name,b in k['schedule']:
    folder=Path('sessions')/name
    assert set(x.name for x in folder.iterdir())=={'BRIEF.md','poems.txt'}
    c=b[0]; paired=c!='A'
    rows=(folder/'poems.txt').read_text().splitlines(); assert len(rows)==120
    ids=[]
    for j,line in enumerate(rows):
        label=f'{j//2+1:03d} {"AB"[j%2]}  ' if paired else f'{j+1:03d}  '
        assert line.startswith(label)
        ids.append(reverse[line[len(label):]])
    assert len(set(ids))==120 and sum(a=='ON' for s,a in ids)==60
    if paired:
        assert sum(a=='ON' for s,a in ids[::2])==30
        for (s,a),(t,d) in zip(ids[::2],ids[1::2]):
            assert (c in 'GC')==(s==t) and a!=d
            h1,h2=[[ch for ch in w if '\u3400'<=ch<='\u9fff'] for w in (text[s][a],text[t][d])]
            length=0
            for l,r in zip(h1,h2):
                if l!=r: break
                length+=1
            match[c].append(length)
    if c in 'AU': assert len({s for s,a in ids})==120
    seen[c].update(ids)
assert all(seen[c]==collections.Counter(list(reverse.values())) for c in 'AGCU')
print('Full fresh coverage reconstructed without item key. No votes.')
for c,v in match.items():
    print(c,'mean',statistics.mean(v),'median',statistics.median(v),'same first',sum(x>0 for x in v),'same first four',sum(x>=4 for x in v))
    assert f'{sum(x>=4 for x in v)}/120' in out
for name in ('brief.md','index_line.txt'):
    if not Path(name).exists(): continue
    f=Path(name).read_text()
    if name=='brief.md':
        assert f.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# ')
        assert all(f'\n## {title}\n' in f for title in ('Verified','What it means','Open questions'))
    else: assert len(f.splitlines())==1
    nums=re.findall(r'(?:D)?[+-]?\d+(?:,\d{3})*(?:\.\d+)?(?:/\d+)?%?',f)
    bad=[x for x in nums if x not in out]
    assert not bad,bad
    print(name,'tokens greppable',len(nums),'sha256',sha(name))
print('PASS')
