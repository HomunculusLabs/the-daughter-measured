"""D66-repl. From this directory: dispatcher/dpy analyze.py

No code is executed from any other run. anchor.py is only Phase 1;
independent.py implements Phase 2 without any data flow from Phase 1.
Only the gate comparison code sees both sets of values.
"""
import sys
sys.dont_write_bytecode = True
import csv
import hashlib
import math
import time
import warnings
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path
warnings.filterwarnings('ignore',message='Failed to initialize NumPy')
ROOT = Path(__file__).resolve().parent
assert Path.cwd()==ROOT
sys.path.insert(0,str(ROOT.parents[1]))
import torch
from tools.common import load, WDIR
import anchor
import independent as ind

ORIG = ROOT.parent / '20261225-xmas-D66'
FOLDER = Path(WDIR)
MODEL = FOLDER/'model.safetensors'
CONFIG = FOLDER/'config.json'
PREREG = ROOT/'PREREG.md'
DIGESTS = {MODEL:'7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90',
           CONFIG:'36905e2a909714a867c95c0b68c1d2563d7e7048c81532bddb2acd359bc80092',
           PREREG:'a47d5348c11d6f6093d5f27003a53b499dc60c6bd43d8cb6985da300d97ba5b7'}
V1 = '4c2df461f1f0a62de539057433eac5e7d1adb2b4cd89c6994ed421019556f3e4'
A = .05/96


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stamp(when):
    print(f'{when} {time.strftime("%Y-%m-%dT%H:%M:%S%z")}')
    for path, target in DIGESTS.items():
        h = digest(path)
        print(f'{when} sha256 {path.name} {h} match={h==target}')
        assert h==target
    raw = PREREG.read_bytes().split(b'\n## Dated correction')[0]
    assert hashlib.sha256(raw).hexdigest()==V1
    print(f'{when} sha256 PREREG v1 prefix {V1} match=True')


def join(v,group):
    return ''.join(anchor.display(v[i]) for i in sorted(group))


def pass_set(out, threshold=A):
    return sorted(r for r,data in out.items() if data[0]<threshold)


def summary(v,t,tags,labels,levels):
    # Per D66 the visible gaps are leave-this-sign-out ('by place')
    # medians, not posterior after conditioning on the sign's own T.
    table = Counter(labels)
    deficits = {i for i,x in enumerate(labels) if x.startswith('DEFICIT')}
    excess = {i for i,x in enumerate(labels) if x.startswith('EXCESS')}
    losses = math.fsum(levels[i-2][3]-t[i] for i in deficits)
    gains = math.fsum(t[i]-levels[i-2][3] for i in excess)
    counts = (table['in line'],len(deficits),table['DEFICIT solid'],len(excess),table['deficit?']+table['excess?'],table['WIDE'],table['NONE'])
    print('class histogram:',dict(table))
    print('in-line/deficit/solid-deficit/excess/doubtful/wide/by-hand =', *counts, 'N=',len(v))
    print('deficit',join(v,deficits),'excess',join(v,excess))
    print(f'visible losses={losses:.8f} -> {losses:.1f} -> {losses:.0f}; gains={gains:.8f} -> {gains:.1f} -> {gains:.0f}')
    print('tag 7:',join(v,tags[7]),'called',join(v,tags[7] & deficits))
    valid = (counts==(332,29,19,4,11,6,2) and round(losses)==877 and round(gains)==37 and set(join(v,excess))==set('酒滴個杯') and set(join(v,deficits & tags[7]))==set('妳她姊妹女姐'))
    return valid,deficits,excess,losses


def phase1(model):
    print('\nPHASE 1 | D66 weights + exact old numerical and RNG conventions')
    file = ORIG/'alphabet.tsv'
    print('comparison-only sha256 D66 alphabet.tsv',digest(file))
    assert digest(file)=='b58ddcbbb634752ac8c383f9c541d0e4c58fc0bb0e36860387df5709439016eb'
    v,t,tags,cls,levels,probs,scans,mismatch = anchor.run(model,file)
    nums,*_ = summary(v,t,tags,cls,levels)
    initial = scans['DEFICIT',1]
    peeled = scans.get(('DEFICIT',2),{})
    pc = lambda data,r: f'{data[r][0]:.5f}' if r in data else 'NA'
    common = nums and not mismatch and pc(initial,7)=='0.00005' and pass_set(scans['EXCESS',1])==[]
    v1 = common and pass_set(initial)==[7]
    v2 = common and pass_set(initial)==[7,88] and pc(initial,88)=='0.00045' and pc(peeled,30)=='0.00055' and pass_set(peeled)==[] and min(peeled,key=peeled.get)==30
    print('anchor v1, requires raw [7]:', 'PASS' if v1 else 'FAILED')
    print('anchor v2, D66 actual [7, 88] then []:', 'PASS' if v2 else 'FAILED')
    return v1,v2,(v,t,tags,cls,levels,probs)


def recompute():
    print('\nPHASE 2 | raw bytes -> independent log path sums; no input from D66 tables or anchor')
    v,t,tags,han = ind.read_raw(FOLDER)
    ind.brute_check()
    ind.validate_tails()
    s = ind.grid()
    print(f'S grid {len(s)} nodes {min(s):.0f}...{max(s):.6f}; variance multiplier 1 or 2; judged iff 95th/5th omitted quantile <=1.5')
    base = ind.estimate(t[2:],s)
    doubled = ind.estimate(t[2:],s,2)
    labels = ['NONE','NONE'] + [ind.classify(b,d) for b,d in zip(base,doubled)]
    levels,probs = [],[]
    for b,d in zip(base,doubled):
        levels.append([b.post[1],b.post[0],b.post[2],b.omitted[1],b.omitted[0],b.omitted[2]])
        probs.append([b.pr_low,b.pr_high,d.pr_low,d.pr_high])
    with open('rederived.tsv','w',encoding='utf-8') as f:
        out = csv.writer(f,delimiter='\t',lineterminator='\n')
        out.writerow('place sign T expected low90 high90 by_place place_low90 place_high90 low high low2 high2 class tag_rows'.split())
        for i,c in enumerate(v):
            data = levels[i-2]+probs[i-2] if i>=2 else ['']*10
            out.writerow([i+1,anchor.display(c),t[i],*data,labels[i],','.join(str(r) for r,a in enumerate(tags) if i in a)])
    return (v,t,tags,labels,levels,probs),han


def compare(one,two):
    value_tests = [a==b for a,b in zip(one[:4],two[:4])]
    levels = sum(a==b for a,b in zip(one[4],two[4]))
    gaps = [abs(x-y) for a,b in zip(one[5],two[5]) for x,y in zip(a,b)]
    print(f'cross-phase identical vocab/T/tags/labels={value_tests}; {levels}/{len(two[4])} signs agree on all 6 quantiles; max abs difference in {len(gaps)} channel probabilities={max(gaps):.4g}')
    return all(value_tests) and levels==len(two[4]) and max(gaps)<1e-9


def mass_report(v,t,tags,labels,levels,probs,deficits,losses,pool):
    focal = set(tags[7]).intersection(pool)
    hits = focal & deficits
    diff = {i:levels[i-2][3]-t[i] for i in deficits}
    part = math.fsum(diff[i] for i in hits)
    print('\nFocal row 7 | place sign T S_with_T S_without_T low-tail-prob doubled-variance class; visible gap if called')
    for i in sorted(focal):
        print(f'{i+1:3d} {v[i]} {t[i]} {levels[i-2][0]:.4f} {levels[i-2][3]:.4f} {probs[i-2][0]:.8f} {probs[i-2][2]:.8f} {labels[i]} gap={diff.get(i,0):.3f}')
    print(f'row 7 members={join(v,focal)}, called={join(v,hits)}, others={join(v,focal-hits)}')
    print(f'row 7 read={sum(t[i] for i in focal)} sum of individual posterior medians={sum(levels[i-2][0] for i in focal):.0f}')
    print(f'row 7 {len(hits)}/{len(focal)} called vs outside {len(deficits-hits)}/{len(pool)-len(focal)} (overall {len(deficits)}/{len(pool)}); called mass={part:.6f}/{losses:.6f} = {part:.1f}/{losses:.1f} = {100*part/losses:.2f}%, other={losses-part:.1f} ({100*(losses-part)/losses:.2f}%)')
    print(f'row 7 called T={sum(t[i] for i in hits)} vs omitted S total={sum(levels[i-2][3] for i in hits):.1f}')
    other = (tags[88]&set(pool))
    print('row 88',join(v,other),'shared with 7',join(v,other&focal),'called',join(v,other&deficits),'called overlap',join(v,other&hits),'only',join(v,(other-focal)&deficits))
    print('largest other contributions:', ' '.join(f'{v[i]}={diff[i]:.1f}' for i in sorted(deficits-hits,key=diff.get,reverse=True)[:6]))


def mc_report(v,tags,ids,scan,title):
    print(f'{title} | {len(ids)} characters {len(scan)} tests | passes at 0.05/96={pass_set(scan)} at 0.05/192={pass_set(scan,A/2)}')
    order = sorted(scan,key=lambda r:(scan[r][0],-scan[r][2],r))
    for j,r in enumerate(order):
        if j<4 or r in (7,88,30):
            p,h,mean = scan[r]
            members = set(ids)&tags[r]
            print(f'  row {r} n={len(members)} {join(v,members)} mean={mean:.7f} hits={h}/400000 plus-one p={p:.9f}')
    return order[0]


def bound_report(ids,pool,tags,low,peeled):
    ok = True
    for r in (7,88,30):
        group = set(ids)&tags[r]
        if len(group)<3:
            continue
        scale = 8192
        while True:
            lo,hi,num1,num2,den = ind.soft_bounds(ids,group,low,scale,reference=pool)
            if not lo<A<=hi or scale>=32768:
                break
            scale *= 2
        # Output endpoints rounded OUTWARD.
        l,h = math.floor(lo*1e12)/1e12, math.ceil(hi*1e12)/1e12
        print(f'exact bound peeled={peeled} row {r} [{l:.12f}, {h:.12f}] ({num1}..{num2} / {den}) scale={scale}, pass={hi<A}, fail={lo>=A}')
        if (not peeled and r==7 and hi>=A) or ((peeled or r==30) and lo<A):
            ok = False
    return ok


def hard_scan(v,tags,ids,flags,title,ref):
    data = {r:ind.hard_tail(ids,group,flags,ref) for r,group in ind.rows(ids,tags).items()}
    print(f'{title}: {len(flags)} flagged {join(v,flags)}, universe {len(ids)}, {len(data)} tests, passes {[r for r,x in data.items() if x[1]<A]}')
    for j,r in enumerate(sorted(data,key=lambda q:data[q][1])):
        if j<4 or r in (7,30,88):
            hits,p = data[r]
            g = set(ids)&tags[r]
            print(f'  {title} row {r} {hits}/{len(g)} {join(v,g & flags)} exact p={p:.12f} Bonf96={min(1.,p*96):.8f}')
    return data


def challenges(fitted,han,deficits,losses):
    v,t,tags,labels,levels,probs = fitted
    pool = [i for i in han if labels[i]!='WIDE']
    assert deficits.issubset(pool)
    removed = [i for i in pool if i not in tags[7]]
    low = {i:probs[i-2][0] for i in pool}
    high = {i:probs[i-2][1] for i in pool}
    mass_report(v,t,tags,labels,levels,probs,deficits,losses,pool)
    print('\nFRESH complete scans: 400000 draws per stage; raw seed=6602501 peeled seed=6602502; ties included, plus one')
    print(f'0.05/96={A:.12f} (~{A:.8f}) and 0.05/192={A/2:.12f}')
    print('strata before:',list(map(len,ind.partition(pool))),'after removing all row 7 without rebucketing:',list(map(len,ind.partition(removed,pool))))
    raw,exc = ind.fresh(pool,tags,(low,high),6602501)
    best = mc_report(v,tags,pool,raw,'unpeeled deficits')
    mc_report(v,tags,pool,exc,'unpeeled excesses')
    print('full scan complete',flush=True)
    peel, = ind.fresh(removed,tags,(low,),6602502,reference=pool)
    mc_report(v,tags,removed,peel,'peeled deficits')
    print('\nCOMBINATORIAL TAIL BOUNDS | exact subset counts for floor-quantized complement scores')
    prec1 = bound_report(pool,pool,tags,low,False)
    prec2 = bound_report(removed,pool,tags,low,True)
    print('\nEXACT HARD FLAGS | focused removals do not refit, remove from both universe and tag')
    hard = hard_scan(v,tags,pool,deficits,'hard',pool)
    for txt in [*ind.FOCAL,'姊妹姐','妳她']:
        surviving = [i for i in pool if v[i] not in txt]
        subset = tags[7].intersection(surviving)
        hit,p = ind.hard_tail(surviving,subset,deficits,pool)
        print(f'  remove {txt} {hit}/{len(subset)} exact p={p:.12f} nominal={p<.05} Bonf96={p<A}')
    print('\nLOCAL | all Han, (T+0.5) <= 0.75 x median of 10 nearest other Han (same offset)')
    design = ind.local_design(han)
    flags = ind.local_flags(t,design)
    local = hard_scan(v,tags,han,flags,'local',han)
    for i in sorted(tags[7]&set(han)):
        nb = sorted(t[j] for j in design[i])
        print(f'  {v[i]} T={t[i]} median T={(nb[4]+nb[5])/2:.1f} ratio={(2*t[i]+1)/(nb[4]+nb[5]+1):.4f} flag={i in flags}')
    calibration = ind.pseudo_tags(t,han,tags[7],design,reference=han)
    print('sensitivity only: raw id eighths 0..383 instead of D66 eligible eighths')
    literal = hard_scan(v,tags,han,flags,'local-raw-id',range(384))
    extra_power = ind.pseudo_tags(t,han,tags[7],design,reference=range(384))
    with open('scan.tsv','w',encoding='utf-8') as f:
        w = csv.writer(f,delimiter='\t',lineterminator='\n')
        w.writerow('row eligible peeled raw_p excess_p peeled_p hard_p local_p local_raw_id_p'.split())
        for r,g in enumerate(tags):
            w.writerow([r,join(v,g.intersection(pool)),join(v,g.intersection(removed)),*[scan[r][0] if r in scan else '' for scan in (raw,exc,peel)],*[scan[r][1] if r in scan else '' for scan in (hard,local,literal)]])
    tested = raw[7][0]<A
    unique_v2 = (best==7 and pass_set(raw) in ([7],[7,88]) and not pass_set(exc) and not pass_set(peel) and prec1 and prec2)
    local_ok = local[7][1]<A and calibration
    print(f'Fresh D66: row7={tested}, uniqueness-after-peeling={unique_v2}, local={local_ok}, power/control={calibration}, raw-id sensitivity={literal[7][1]<A and extra_power}')
    return tested,unique_v2,local_ok,pass_set(raw)==[7]


def main():
    start = time.monotonic()
    print('D66-repl | original runs/20261225-xmas-D66 | statistical headline only')
    stamp('START')
    for path in ('analyze.py','anchor.py','independent.py'):
        print('sha256',path,digest(ROOT/path))
    torch.set_num_threads(1)
    model = load(threads=1)
    print('torch',torch.__version__,'threads',torch.get_num_threads(),'device',model.W['bias'].device)
    assert torch.get_num_threads()==1 and model.W['bias'].device.type=='cpu'
    v1,v2,reference = phase1(model)
    print('Registration: v1 misread a single theme as a single unpeeled pass; D66 output lines 438-466 give [7,88] then none. Dated v2 correction frozen before writing the analysis or computing either phase.')
    # Do not let a positive independent check count without an anchor.
    if v1 or v2:
        fitted,han = recompute()
        match = compare(reference,fitted)
        good,deficits,_,losses = summary(*fitted[:5])
        if match and good:
            row,unq,control,raw_only = challenges(fitted,han,deficits,losses)
        else:
            row=unq=control=raw_only=False
    else:
        print('Neither anchor passed: Phase 2 not run.')
        row=unq=control=raw_only=False
    def decide(gate,unique):
        if not gate or not row:
            return 'FAILED'
        return 'REPLICATED' if unique and control else 'PARTIALLY'
    text = model.generate('~',80,temperature=.85,seed=20261225)
    (ROOT/'poem.txt').write_text(text+'\n',encoding='utf-8')
    print('\nRitual only: stock ~, 80 new chars, 0.85, seed 20261225; poem.txt sha256',digest(ROOT/'poem.txt'))
    stamp('END')
    print('elapsed seconds',format(time.monotonic()-start,'.2f'))
    print('VERDICT initial v1 (mistaken target):',decide(v1,raw_only))
    print('VERDICT corrected v2 (actual D66 headline):',decide(v2,unq))
    print('Direction from counts: UNRESOLVED. Not a replication of separate historical, lexical, swap or poem tests.')


if __name__=='__main__':
    class Log:
        def __init__(self,stream):
            self.stream = stream
        def write(self,text):
            sys.__stdout__.write(text)
            return self.stream.write(text)
        def flush(self):
            self.stream.flush()
            sys.__stdout__.flush()
    with (ROOT/'output.txt').open('w',encoding='utf-8',buffering=1) as out, redirect_stdout(Log(out)):
        main()
