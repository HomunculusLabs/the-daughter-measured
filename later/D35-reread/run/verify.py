"""Mechanical checks from disk, without importing the analysis, blind tool or their functions.
Run AFTER lock + analyze.py. No model calls, no writes outside the current directory.
"""
import csv, json, math, re, hashlib
from pathlib import Path as P
from collections import defaultdict, Counter

def txt(p):return P(p).read_text()
def js(p):return json.loads(txt(p))
def sha(p):return hashlib.sha256(P(p).read_bytes()).hexdigest()
def tsv(p):return list(csv.DictReader(txt(p).splitlines(),delimiter='\t'))
old=P('../20261224-wave4-D35');out=txt('output.txt');log=[]
def passed(s):print('PASS',s);log.append('PASS '+s)
locks=[js(n) for n in ('commit.json','ratings.lock','all.lock')]
for m in locks:
    for p,h in m['files'].items():assert sha(p)==h
assert locks[0]['time']<locks[1]['time']<locks[2]['time'] and sha('key.json')==locks[0]['key_sha']
assert sha('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')==locks[0]['weights']
assert sha('PREREG.md') in out and sha('key.json') in out and sha('all.lock') in out
passed('Commitments and weight hash')
rows=tsv('paired.tsv');blind=dict(s.split() for s in txt('blind.txt').splitlines());calls={str(i):tok for i,tok in enumerate(' '.join(txt(p) for p in sorted(P('.').glob('judge??.txt'))).split(),1)}
assert len(rows)==1107 and len(calls)==len(blind)==1167
assert all(blind[i].startswith(calls[i][:2]) for i in blind)
assert len({r['blind_id'] for r in rows})==len(rows)
main={r['blind_id'] for r in rows};extra=set(blind)-main
assert len(extra)==60 and all(int(i)>767 and any(blind[str(j)]==blind[i] and calls[str(j)][2]==calls[i][2] and set(calls[str(j)][3:])==set(calls[i][3:]) for j in range(1,401)) for i in extra)
assert len(set(blind.values()))==1105
passed('1107 rows, 1105 texts, 60 repeated checks; all call prefixes; same decisions on repeats')
source={};orig={}
for s,suf in [('1',''),('2','2')]:
    for line in txt(old/f'sheet{suf}.txt').splitlines():
        if line.strip():i,x=line.split();source[s,i]=x
    for line in txt(old/f'ratings{suf}.txt').splitlines():
        if line.strip():i,n,h,t=line.split();assert source[s,i].startswith(h);orig[s,i]=n,t
assert len(source)==len(orig)==len(rows) and set(source)=={(r['sheet'],r['orig_id']) for r in rows}
places={};bytext=defaultdict(list);cross=Counter()
for r in rows:
    identity=r['sheet'],r['orig_id'];bid=r['blind_id'];x=r['scroll'];bytext[x].append(r)
    assert source[identity]==x==blind[bid]
    assert orig[identity]==(r['old_grade'],r['old_tags'])
    assert calls[bid][2:]==r['new_grade']+r['new_tags']
    cross[r['old_grade'],r['new_grade']]+=1
    for sl in r['slots_arm:theme:rank'].split(';'):
        assert sl not in places;places[sl]=r
assert len(places)==1270
passed('Complete join of original texts and ratings, all 1270 filled slots accounted for')
# Use whitespace splitting rather than the fixed-field parser.
letters=dict(zip('moon|water|garden|winter|lamp and wine|clothes|music|jade and gold|letters|home|road|any'.split('|'),'mwgclsujthr-'))
filled=set();missing=[]
for part in txt(old/'output.txt').split('ALL PICKS — ')[1:]:
    arm=part.split(',')[0]
    for l in part.splitlines()[2:]:
        if not l.strip():break
        fields=l.split();j=next(i for i,w in enumerate(fields) if w.isdigit());t=letters[' '.join(fields[:j])]
        rank=int(fields[j]);sl=f'{arm}:{t}:{rank}'
        if fields[-1]=='empty':
            missing.extend((arm,t,k) for k in range(rank,int(fields[-2])+1));continue
        assert sl in places and sl not in filled;filled.add(sl);r=places[sl]
        assert (r['scroll'],r['old_grade'],set(r['old_tags']))==(fields[j+4],fields[j+1],set(fields[j+2]))
assert set(places)==filled and len(missing)==10
passed('Original ALL PICKS rows, ranks, targets, marks and 10 empties')
n=len(rows);a=sum(r['old_grade']=='2' for r in rows);b=sum(r['new_grade']=='2' for r in rows)
expected=(a*b+(n-a)*(n-b))/(n*n);observed=sum(k for (i,j),k in cross.items() if (i=='2')==(j=='2'))
kappa=(observed/n-expected)/(1-expected)
assert f'binary agreement={observed}/{n}' in out and f'kappa={kappa:.4f}' in out
assert cross['2','0']==cross['0','2']==0 and cross['2','1']==164 and cross['1','2']==37
assert (n,a,b,observed)==(1107,664,537,906)
passed(f'Raw cross-tab, ready agreement {observed}/{n}, kappa {kappa:.4f}')
truth={};side={}
for flag,arms in [('f',{'OFF6','OFF5','R2'}),('o',{'ON6','ON5','R1'})]:
    side[flag]={r['scroll'] for k,r in places.items() if k.split(':')[0] in arms}
for line in txt('guess.txt').splitlines():
    i,x=line.split();ff=[k for k in side if x in side[k]];assert len(ff)==1;truth[i]=ff[0]
assert Counter(truth.values())=={'f':50,'o':50}
hit=sum(a==b for a,b in zip(''.join(txt('guess-calls.txt').split()),truth.values(),strict=True))
assert f'Guess correct={hit}/100' in out
passed(f'Guess eligibility, balance, and hits {hit}/100')
# Count results per arm and theme.
means=defaultdict(lambda:defaultdict(Counter))
for k,r in places.items():
    a,t,_=k.split(':');z=means[a][t];z['filled']+=1
    for reader in ('old','new'):
        ok=r[reader+'_grade']=='2';z[reader+'Ready']+=ok
        z[reader]+=ok and (t=='-' or t in r[reader+'_tags'])
    z['shared']+=all(r[w+'_grade']=='2' and (t=='-' or t in r[w+'_tags']) for w in ['old','new'])
for a,g in means.items():
    k=sum(g.values(),Counter());d=len(g)*20 if a!='BOOK' else 60
    line=next(s for s in out.splitlines() if s.startswith(a+' filled '))
    assert f"filled {k['filled']}/{d}" in line
    assert all(f"{who} ready={k[who+'Ready']}/{k['filled']}" in line for who in ('old','new'))
    if a!='BOOK':
        assert re.findall(r'(?<!both )good=(\d+)/',line)==[str(k['old']),str(k['new'])]
        assert f"both good={k['shared']}/{d}" in line
    else:assert f"both ready {k['shared']}" in line
passed('All old/new ready, good, filled, and intersections from TSV')
# Additional numerical check only. Exact conditional bootstrap distribution for two equal-size
# themed arms: X - Y = X + (N-Y) - N, sum of independent binomials. Integer weights, no Monte Carlo.
def exact(a,b,w):
    hist=[1];n=20*len(means[a]);assert len(means[a])==len(means[b]);assert all(z['filled']==20 for z in means[a].values())
    for arm in [a,b]:
        for cell in means[arm].values():
            p=cell[w] if arm==a else 20-cell[w]
            probs=[math.comb(20,i)*(p**i)*((20-p)**(20-i)) for i in range(21)]
            new=[0]*(len(hist)+20)
            for i,h in enumerate(hist):
                if h:
                    for j,y in enumerate(probs):new[i+j]+=h*y
            hist=new
    tot=sum(hist);assert tot==20**(2*n)
    def q(t):
        cum=0
        for j,h in enumerate(hist):
            cum+=h
            if 40*cum>=t*tot:return (j-n)/n
    return q(1),q(39)
for a,b,bar in [('OFF6','ON6',-.15),('R3','R1',0),('R3','R2',0)]:
    line=next(l for l in out.splitlines() if l.startswith(a+'-'+b+' good:'))
    for w in ['old','new']:
        l,h=exact(a,b,w)
        sim=re.search(r'\[([+-][.\d]+), ([+-][.\d]+)\]',line.split(w+' ')[1]);lo,hi=map(float,sim.groups())
        assert abs(lo-l)<.011 and abs(hi-h)<.011 and (lo>bar)==(l>bar)
        passed(f'Exact conditional bootstrap sensitivity: {a}-{b} {w} [{l:+.3f}, {h:+.3f}] agrees on margin decision')
# Check that consensus is precisely the stated intersection with original delivery.
def unpack(p):
    entries=[];themes={}
    for l in txt(p).splitlines():
        if not l.strip():continue
        if l.startswith('#'):
            m=re.fullmatch(r'# (.+) \((\d+)\)',l)
            if m:t=m.group(1);themes[t]=int(m.group(2))
        else:entries.append((t,l))
    assert Counter(k for k,x in entries)==themes and len(themes)==11
    return entries
prior=unpack(old/'good-scrolls.txt');after=unpack('consensus-scrolls.txt');delivery=tsv('delivery.tsv');assert prior==[(r['theme'],r['scroll']) for r in delivery]
assert len(prior)==273 and len(after)==191
kept=[]
for (t,x),r in zip(prior,delivery,strict=True):
    candidates=bytext[x];assert candidates and any(y['old_grade']=='2' and letters[t] in y['old_tags'] for y in candidates)
    grade=all(y['new_grade']=='2' for y in candidates);target=all(letters[t] in y['new_tags'] for y in candidates)
    assert r['status']==('keep' if grade and target else 'both' if not grade and not target else 'sense' if not grade else 'theme')
    if grade and target:kept.append((t,x))
assert after==kept and len({l for t,x in after for l in re.findall('[^。，？！]+',x)})==len(after)*2
assert Counter(r['status'] for r in delivery)==dict(keep=191,sense=75,theme=6,both=1)
assert {r['theme'] for r in delivery if r['status'] in ('theme','both')}=={'jade and gold'}
passed('Delivery order, 191/273 consensus and failure breakdown, no repeated line')
assert txt('brief.md').startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# ')
assert re.findall('^## .+$',txt('brief.md'),re.M)==['## Verified','## What it means','## Open questions']
assert len(txt('index_line.txt').splitlines())==1 and len(js('followups.json'))<=2
for p in ['brief.md','index_line.txt']:
    fields=re.findall(r'[+-]?\d+(?:\.\d+)?(?:/\d+)?%?',txt(p));absent=[x for x in fields if x not in out]
    assert not absent,absent
    passed(f'{p}: {len(fields)}/{len(fields)} numerical references found verbatim in output.txt')
for s in ['我的玉兒，你還在嗎？','花開的酒。我記得你。']:
    assert s in out and s in txt('brief.md') and s in bytext
assert 'VERDICT PARTIAL 2/3 [True, True, False]' in out
passed('Verbatim Chinese examples and verdict')
passed('All checks complete. Output SHA256 '+sha('output.txt'))
P('verify.txt').write_text('\n'.join(log)+'\n')
