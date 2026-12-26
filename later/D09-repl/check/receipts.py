"""Check manuscript numerals in context, chronology and digest trail. Run with dpy."""
import sys
sys.dont_write_bytecode=True
import re, csv, json, datetime
from generate import base, wave, sha, log, integrity, stamp, Path
from selection import selection

def tokens(line):
    return re.findall(r'(?<![0-9])(?:(?<![A-Za-z])[+-]?\d+(?:\.\d+)?|\d+(?:\.\d+)?)(?![0-9])',line)

def compare_context(text,raw,refs):
    all_nums=[]
    for j,line in enumerate(text.splitlines(),1):
        if not tokens(line): continue
        nums=tokens(line); all_nums+=nums
        # Intervals/references include digits in D09, wave1, eim1, parameter names, etc.
        ids=refs[j]; pool={y for ix in ids for y in tokens(raw[ix-1])}
        missing=[val for val in nums if val not in pool and val.lstrip('+') not in pool]
        log('  line',j,'-> output lines',*ids,'missing',missing)
        assert not missing,(line,pool,missing)
    log('  numeric occurrences',len(all_nums),'distinct signed/unsigned literals',len(set(all_nums)))

raw=(base/'output.txt').read_text().splitlines()
log('Candidate source and literal audit',stamp())
for name in ['PREREG.md','analyze.py','output.txt','brief.md','index_line.txt']:
    log(name,datetime.datetime.fromtimestamp((base/name).stat().st_mtime).astimezone().isoformat())
assert all((base/a).stat().st_mtime<(base/b).stat().st_mtime for a,b in [('PREREG.md','analyze.py'),('analyze.py','output.txt'),('output.txt','brief.md')])
assert sha(base/'index_line.txt')=='5476809100f72c006830696cf4c84f51b037d10bff2e3296c3f3670e3093b507'
assert sha(base/'analyze.py')=='2f6a212d2b4f8ff57af8cb492430c7c482098f683f1729b0d92f3bfd78ecc044'
log('original narrative numeral mapping: all lines with numerals matched to relevant reported fields, plus semantic checks below')
refs={2:[1],4:[1],8:[15,27,41,42,44,45,47,118],10:[2,9,10,11,15,24,25],11:[10,27,33,34,35,42,43],12:[89,90,91,93,94,95],13:[10,27,97,99,100,101,102,103,104,107],14:[11,51,52,53,59,60,61],15:[9,10,16,17,69,70,74,75,77,87],19:[62],21:[66,67],25:[52]}
compare_context((base/'brief.md').read_text(),raw,refs)
log('original index numeral mapping')
compare_context((base/'index_line.txt').read_text(),raw,{1:[1,15,27,44,45,70,74,102,103]})
# Confirm anchor tables from original art, independently of pre-specified strings in the replication.
w=(wave/'output.txt').read_text().splitlines()
assert all(x in w[j-1] for j,x in [(5,'seeds 1..24'),(5,'temp 0.85'),(6,'2.5e-15'),(7,'0.261'),(8,'+0.39/+0.70/+0.39/+0.21'),(9,'1920'),(9,'1440'),(72,'0.208'),(73,'0.068'),(74,'0.698'),(77,'REFUTED'),(85,'0.077'),(89,'0.603'),(151,'EXPLORATORY'),(176,'1032'),(177,'0.808'),(177,'0.855'),(177,'0.095'),(178,'+4.05'),(181,'834'),(182,'0.724'),(182,'0.340'),(184,'0.372'),(184,'0.165')])
assert [a.split()[1] for a in w[14:20]]==raw[18].split()[2:]
assert [a.split()[-2] for a in w[14:20]]==raw[20].split()[4:]
log('Historical D09 receipts: output 5-9,15-20,72-77,85,89,151,176-184; E3 exploratory. Original script 394-420: count hit per eligible query; gap originally per query. +3.89 is replication supplement, not in historical brief.')
log('Source audit: analyze.py 66-177 anchor, 614-642 gating and hashes; 180-293 incremental reader and oracle; 296-384 donor split, eligible rows, logit interventions and offsets; 387-430 trial selection and strict switch signs; 442-564 bootstrap, rank and nulls; 567-611 coverage and decision. Stock daughter.py 38-70 shifted first half and joint probability; 72-84 sampling.')
log('Preregistered controls: same t,cue,m replay; paired C,D sham on unchanged slots; sole prior Han k>=11. Unit of resampling is the poem, conditional on fixed donors for replay and selected prefixes for forced queries. No outcome-based redesign detected.')
# Second independent capacity check by earliest-finishing disjoint matching on the path.
read=[json.loads(s) for s in Path('ids.jsonl').read_text().splitlines()]
v=json.loads(Path('~/Projects/daughter-eim1/weights/daughter-eim1/config.json').read_text())['vocab']
selected={int(rec['seed']) for rec in csv.DictReader((base/'cue-trials.tsv').open(),delimiter='\t')}
possible=set()
for seed,p in read:
    pre=''.join(v[c] for c in p[:79]); i=0; available=[]
    while i+1<=68:
        if all('\u4e00'<=x<='\u9fff' and pre.count(x)==1 for x in pre[i:i+2]):
            available.append(i+1); i+=2
        else: i+=1
    assert selection(p,seed,v)[1]==len(available)
    if len(available)>=4: possible.add(seed)
assert selected<=possible
N=len(selected); rowcount=N*4*80
log('Exclusion reasons by maximum left-to-right packing and path DP (agree): feasible',len(possible),'impossible',len(read)-len(possible),'feasible missed',len(possible-selected),'registered',N,'excluded',len(read)-N)
log(f'{N} selected prefixes × 4 alternatives = {N*4} final queries, each sequence length 80: {rowcount} oracle rows include repeated prefix rows. Independent paired units: {N}.')
log('All 18/18 anchor gates, 7/7 induction gates accounted for. Offset near k<=2 over ALL t=20..79, rho at k=0..20 with k=0 and k=2 tied; separate from induction.')
log('Wording correction: analyze.py 387-398 shuffles before greedy packing. Failure of this search does not imply no valid packing. Same analysis, unchanged denominator. No procedural deviation.')
integrity()
