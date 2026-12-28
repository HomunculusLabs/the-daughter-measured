"""D153 post-verdict only. dpy supplement.py immediately after analyze.py. No model calls."""
from pathlib import Path
import csv, hashlib, math, statistics

def digest(file): return hashlib.sha256(Path(file).read_bytes()).hexdigest()
def read(file):
    with Path(file).open(encoding='utf8') as f:
        return list(csv.DictReader(f,delimiter='\t'))
def summary(data):
    avg=statistics.mean(data)
    e=1.96*statistics.stdev(data)/math.sqrt(len(data))
    return avg,avg-e,avg+e

def report(label,data):
    m,l,u=summary(data)
    lines.append(f'{label} n={len(data)} log={m:+.8f} [{l:+.8f}, {u:+.8f}] factor={math.exp(m):.6f} 95% [{math.exp(l):.6f}, {math.exp(u):.6f}]')

prefix=Path('output.txt').read_bytes()
assert b'D153 VERDICT' in prefix and b'EXPLORATORY APPENDIX' not in prefix
for name in ['PREREG.md','direct.tsv','pairs.tsv','fresh.txt','bank.txt']:
    assert digest(name).encode() in prefix
lines=['EXPLORATORY APPENDIX | after registered verdict, no model calls or decision changes',
       f'original log prefix sha256 {hashlib.sha256(prefix).hexdigest()}',
       f'ADDENDUM.md {digest("ADDENDUM.md")} supplement.py {digest("supplement.py")}']
D=read('direct.tsv'); M=read('pairs.tsv')
for name in ('loss','off_loss'):
    x=[float(r[name]) for r in D]; y=[float(r['F']) for r in D]
    a=statistics.mean(x)/statistics.mean(y)
    infl=[(v-a*w)/statistics.mean(y) for v,w in zip(x,y)]
    h=statistics.stdev(infl)*1.96/math.sqrt(len(D))
    lines.append(f'share of mean F removed, paired delta-method {name} {a:.3%} 95% [{a-h:.3%}, {a+h:.3%}]')
report('direct left_cut_minus_off',[float(r['F_cut'])-float(r['F_off']) for r in D])
S=[r for r in M if r['endpoint_index']==r['k']]
assert len(S)==sum(int(r['position_gap'])==0 for r in M)
for label in 'end_F nonfinal_F diff_loss end_value_gain nonfinal_value_gain'.split():
    report('same absolute position '+label,[float(r[label]) for r in S])
pair=M[0]
P=Path('fresh.txt').read_text().splitlines()[int(pair['seed'])-1530867001][:int(pair['endpoint_index'])]
Q=Path('bank.txt').read_text().splitlines()[int(pair['control'])-1530870001][:int(pair['k'])]
assert P[int(pair['previous_index'])]==Q[int(pair['h'])]==pair['previous']
lines.append(f'first pair, illustration only (before candidate) {pair["seed"]}: {P} | {pair["control"]}: {Q} | cue={pair["previous"]} | followers={pair["follower"]} and {pair["nonbreak"]} | donors={pair["donor_A"]} and {pair["donor_B"]}')
lines.append('END EXPLORATORY | registered log preserved')
text='\n'.join(lines)+'\n'
with open('output.txt','a',encoding='utf8') as f: f.write(text)
print(text,end='')
