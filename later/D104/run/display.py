"""D104 display addendum, after analyze.py. No new outcomes or fitted statistics.
Recompute printed means/counts in scalar form using the saved rows; show percentages
and illustrate the first retained page (first by seed, irrespective of result).
"""
from pathlib import Path
import csv, json, math, hashlib, collections, itertools
from statistics import fmean
import sys
sys.dont_write_bytecode = True

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
output = Path('output.txt')
mark = '--- D104 display.py: derived units and first-page illustration, post-run ---'
text = output.read_text().split(mark)[0]
assert 'PASS: stock oracle' in text
for p in ['PREREG.md','analyze.py','screen.jsonl','trials.tsv','poem.txt']:
    assert sha(p) in text
vocab = json.loads(Path('~/Projects/daughter-eim1/weights/daughter-eim1/config.json').read_text())['vocab']

def han(c): return '\u4e00' <= vocab[c] <= '\u9fff'
screen = [json.loads(line) for line in Path('screen.jsonl').read_text().splitlines()]
# Recheck eligibility by testing disjoint pairs of cue pairs, independent of greedy assignment.
eligible = {}
for seed,seq,reason,selection in screen:
    jobs = [j for j in range(2,69) if han(seq[j]) and han(seq[j-1]) and seq.count(seq[j-1])==1]
    targets = [(p,q) for p,q in itertools.combinations(jobs,2) if q-p>=6 and seq[p]==seq[q]]
    valid = {}
    for p,q in targets:
        left = [c for c in jobs if min(abs(c-p),abs(c-q))>=2 and seq[c]!=seq[p]]
        others = [(c,d) for c,d in itertools.combinations(left,2) if d-c>1 and seq[c]!=seq[d]]
        if others: valid[(p,q)] = min(abs(c-p)+abs(d-q) for c,d in others)
    want = 'eligible' if valid else 'no_decoys' if targets else 'no_target'
    assert want==reason
    if valid:
        p,q,c,d = (j+1 for j in selection)
        assert abs(c-p)+abs(d-q)==valid[p,q]
        eligible[seed] = (seq,selection)

with Path('trials.tsv').open() as f: rows = list(csv.DictReader(f,delimiter='\t'))
assert [int(row['seed']) for row in rows]==list(eligible)[:len(rows)]
assert len(rows)==1024 and len(screen)==1861
mean = collections.defaultdict(list)
def add(label,*stats): mean[label].append(stats)
maxdiff=0.
for row in rows:
    seq,sel = eligible[int(row['seed'])]
    pos = [int(row['i'+z]) for z in 'ABCD']
    assert sorted(pos[:2])+sorted(pos[2:])==sel and sorted(row['passOrder'])==list('ABCD')
    assert len({i for s in pos for i in (s,s+1)})==8
    assert all(int(row[z])==seq[pos[j]] and seq.count(int(row[z]))==1 for j,z in enumerate('ABCD'))
    assert seq[pos[0]+1]==seq[pos[1]+1]==int(row['y'])
    assert len({seq[i+1] for i in pos})==3
    for arm in ('natural','traded'):
        for mode in ('off','stock','static','swapped'):
            stats=[]
            for h in (0,1):
                # Directly score each query towards the slot following its partner, in fixed row order.
                v=[float(row[f'{arm}.{mode}.h{h}.d{cue}'])*(-1 if (j+h)%2 else 1) for j,cue in enumerate('ABCD')]
                stats.append([((a+b)/2,int(a>0 and b>0),(int(a>0)+int(b>0))/2) for a,b in [v[:2],v[2:]]])
            if mode=='swapped':
                for j,name in enumerate(['real','sham']):
                    k=fmean(orig[h][j][0]-stats[h][j][0] for h in (0,1))/2
                    prefix=arm+'.'+name+'.'
                    maxdiff=max(maxdiff,abs(k-float(row[prefix+'K.0'])))
                    for bit in range(4):
                        # Subset-size Shapley formula rather than averaging the permutations again.
                        phi=0.
                        for mask in range(16):
                            if mask & (1<<bit): continue
                            delta=float(row[prefix+f'transfer.{mask+(1<<bit)}'])-float(row[prefix+f'transfer.{mask}'])
                            phi+=delta/(4*math.comb(3,mask.bit_count()))
                        maxdiff=max(maxdiff,abs(phi-float(row[prefix+f'phi.{bit}'])))
                for key in ['K.0','R.0','phi.0','phi.1','phi.2','phi.3']:
                    lab={'K.0':'K','R.0':'R'}.get(key,['L0H0','L0H1','L1H0','L1H1'][int(key[-1])]+'.phi')
                    add(arm+'.off.'+lab,*[float(row[arm+'.'+name+'.'+key]) for name in ('real','sham')])
                continue
            if mode=='off': orig=stats
            for i,name in enumerate(('T','switch','single')):
                add(arm+'.'+mode+'.'+name,*[fmean(stats[h][j][i] for h in (0,1)) for j in (0,1)])
            if mode!='static':
                add(arm+'.'+mode+'.both_hist',*[stats[0][j][1]*stats[1][j][1] for j in (0,1)])
                add(arm+'.'+mode+'.m_positive',*[fmean(stats[h][j][0]>0 for h in (0,1)) for j in (0,1)])
assert maxdiff<1e-9
lines=[mark,'No model rerun. Screen and saved contrasts checked from screen.jsonl and trials.tsv; subset-size attribution vs permutation attribution.']
for key,pairs in mean.items():
    r,s=[fmean(col) for col in zip(*pairs)]
    nums=[r,s,r-s]
    hit=next(line for line in text.splitlines() if line.startswith(key+' ') and '[' in line)
    for v,num in zip(nums,[hit.split()[i] for i in (1,4,7)]): assert abs(float(num)-v)<0.000005001,(key,num,v)
    if key.endswith(('.switch','.both_hist','.single','.m_positive')):
        den=len(pairs)*{'switch':2,'both_hist':1,'single':4,'m_positive':2}[key.split('.')[-1]]
        lines.append(f'{key} real {round(r*den)}/{den} = {100*r:.2f}%, sham {round(s*den)}/{den} = {100*s:.2f}%, gap {100*(r-s):.2f} percentage points')
    elif key.endswith('.phi'):
        ratio=r/fmean(a for a,b in mean[key.split('.')[0]+'.off.K'])
        assert f'{key}/K ratio of means {ratio:.5f}' in text
        lines.append(f'{key}/K {100*ratio:.2f}%')
lines.append(f'Screened {len(screen)} / selected {len(rows)}; scalar check of {len(mean)} real/sham mean pairs & gaps; max absolute K or attribution mismatch {maxdiff:.9g}.')
r = rows[0]
A,B,C,D,y = (vocab[int(r[c])] for c in 'ABCDy')
p,q = int(r['iA'])+1,int(r['iB'])+1
lines.append(f'Illustration only: first selected seed {r["seed"]} A={A} B={B} C={C} D={D} y={y}; slot P={p}, Q={q}. d=score(P)-score(Q).')
for h,(x,z) in enumerate([(A,B),(B,A)]):
    da,db = [float(r[f'natural.off.h{h}.d{c}']) for c in 'AB']
    lines.append(f'History {h}: P {x}{y} Q {z}{y} | d({A})={da:.5f} d({B})={db:.5f} aligned margin {(-1)**h*(da-db)/2:.5f}')
lines.append('display.py sha256 '+sha('display.py'))
extra='\n'.join(lines)+'\n'
if mark not in output.read_text():
    with output.open('a') as f: f.write(extra)
assert output.read_text()==text+extra
print(extra,end='')
