"""Run after dpy support.py via dpy analyze.py in D117-v. Uses our own sources.py.
All estimands from raw response files. Never launches readers or imports D117 code.
"""
import sys
sys.dont_write_bytecode=True
import math, itertools,random,io,contextlib,re
from collections import Counter,defaultdict
from fractions import Fraction as F
from pathlib import Path
from sources import read_all,ROOT,attest,js,Report,sha

G='RVL'; tests=['LR','VR','LV']

def pct(z):return f'{float(z*100):.2f}%'
def pp(z):return f'{float(z*100):+.2f}'
def signed_range(xs):return '['+', '.join(pp(z) for z in xs)+']'

def card(tally,where):
    total=Counter((t.arm,t.score) for t in tally); n=len(tally)//2
    counts={a:[total[a,str(q)] for q in range(3)] for a in 'FS'}
    assert all(sum(counts[a])==n for a in counts)
    ff,ss=counts['F'][-1],counts['S'][-1]
    delta=F(ff-ss,n); pos=ff+ss
    evidence=[]
    for a,c in counts.items():
        evidence.append(f'{a} {c[2]}/{n} ({pct(F(c[2],n))}) grades 0/1/2='+ '/'.join(map(str,c)))
    line=f'{where} '+' | '.join(evidence)+f' | F-S {pp(delta)} pp | overall {pos}/{2*n} ({pct(F(pos,2*n))})'
    attest(line);print(line)
    return delta,ff,ss,n


def exact(people,scores,overall=False):
    def stat(p):
        return sum(scores[i] for i in p[:2])-sum(scores[i] for i in p[-2:])
    # Whole-reader relabeling: keep one ordering per label allocation.
    perm=lambda v:(x for x in itertools.permutations(v) if all(x[j]<x[j+1] for j in range(0,len(x),2)))
    members=people['L']+people['R']; diff=stat(members)
    reference=[stat(x) for x in perm(members)]
    n=sum(abs(v)>=abs(diff) for v in reference);p=F(n,len(reference));floor=F(2,len(reference))
    print('Conditional L-R',('level' if overall else 'interaction'),'session allocations (numerators):',reference,'observed',diff,f'p={float(p):.4f} ({n}/{len(reference)}) floor p={float(floor):.4f}')
    if overall:
        attest(f'All grades: exploratory two-sided reader p on overall share marked 2, L vs R {float(p):.4f}');return
    attest(f'Conditional exact two-sided p={float(p):.4f} ({n}/{len(reference)}) | best possible p={float(floor):.4f}')
    def dispersion(v):
        z=[scores[i]+scores[j] for i,j in zip(v[0::2],v[1::2])]
        return sum((u-w)**2 for u,w in itertools.combinations(z,2))
    members+=people['V'];observed=dispersion(members);hist=Counter(dispersion(x) for x in perm(members))
    size=sum(hist.values());k=sum(nn for v,nn in hist.items() if v>=observed);p2=F(k,size)
    print('Omnibus whole-reader allocations',dict(sorted(hist.items())),f'observed {observed} p={float(p2):.4f} ({k}/{size}); design floor {6/size:.4f}')
    attest(f'Omnibus exact p={float(p2):.4f} ({k}/{size}) | best possible p={6/size:.4f}')


def boots(a,people,contrasts):
    # A block's signed sufficient statistic uses raw top votes +1 on F, -1 on S.
    blocks=sorted({v.block for v in a}); N=len(blocks);M=len(a)//len(people)//2
    tally={j:[0]*N for j in range(1,7)}
    for v in a:
        if v.score=='2':tally[v.slot][v.block]+=1 if v.arm=='F' else -1
    print('Signed A top votes by construction block, slots 1..6',tally)
    rng=random.Random(117272); reps=20000; hist=defaultdict(Counter)
    for _ in range(reps):
        # Reconstruct draws as uniform coordinates -> frequency weights (one block draw shared across the three groups).
        w=Counter(int(N*rng.random()) for _ in blocks)
        vals={i:sum(row[b]*k for b,k in w.items()) for i,row in tally.items()}
        fixed={};cross={}
        for g in G:
            i,j=people[g];k=(rng.random()<.5)+(rng.random()<.5)
            fixed[g]=vals[i]+vals[j];cross[g]=k*vals[i]+(2-k)*vals[j]
        for pair in tests:
            x,y=pair
            hist[pair,'cross'][cross[x]-cross[y]]+=1
            hist[pair,'block'][fixed[x]-fixed[y]]+=1
    def quant(h,t):
        rank=math.ceil(t*reps)
        for i in sorted(h):
            rank-=h[i]
            if rank<=0:return F(i,M)
        raise ValueError('short sample')
    def band(h):return tuple(quant(h,t) for t in (F(1,40),F(39,40)))
    print('20000 crossed draws, seed 117272, empirical central 95%, inverse CDF. Sessions sampled within group; identical block weights across groups.')
    for pair in tests:
        x,y=pair;cr=band(hist[pair,'cross']);bl=band(hist[pair,'block'])
        de=contrasts[pair];single=[F(2*(sum(tally[i])-sum(tally[j])),M) for i,j in itertools.product(people[x],people[y])]
        assert sum(single)/len(single)==de
        line=f'{x}-{y} {pp(de)} pp | crossed {signed_range(cr)} | fixed-readers blocks {signed_range(bl)} | individual reader contrasts {signed_range((min(single),max(single)))} all {list(map(pp,single))}'
        print(line);attest(line)
        if pair=='LR':
            assert cr[0]<=0<=cr[1];attest('UNDERPOWERED PILOT — UNRESOLVED')
            print('D117 primary exact fraction',de,'crossed endpoints',*cr,': UNRESOLVED. Resampling is descriptive, not a population interval or equivalence test.')


def panel_a(marks,rows,ls,brief):
    a=[v for v in marks if v.task=='A']; groups={g:[v for v in a if v.group==g] for g in G}
    people={g:sorted({v.slot for v in group}) for g,group in groups.items()}
    assert sorted(map(len,people.values()))==[2,2,2]
    print('Panel A | independent tabulation by session and group; 2 top, 1 almost, 0 broken/stuck.')
    score={};levels={};total={}; tops=defaultdict(Counter);arms={v.seed:v.arm for v in a}
    for v in a:tops[v.seed][v.group]+=int(v.score=='2')
    for g,group in groups.items():
        for j in people[g]:
            ballots=sorted([v for v in group if v.slot==j],key=lambda v:v.pos)
            _,f,s,n=card(ballots,f'A {g} session {j}');score[j]=f-s;levels[j]=f+s
            halves=[];diff=[]
            for half in (ballots[:n],ballots[n:]):
                wins=Counter(v.arm for v in half if v.score=='2');halves.append(wins.total());diff.append(pp(F(wins['F']-wins['S'],n//2)))
            phrase=f'top marks by displayed half: {halves} of {n} ; gaps pp {diff}';print(phrase);attest(phrase)
        total[g]=card(group,f'A {g} combined');delta,f,s,n=total[g]
        assert f'| {f}/{n} | {s}/{n} | {pp(delta)} points | {pct(F(f+s,2*n))} |' in brief
        disagree=sum(t[g]==1 for t in tops.values());phrase=f'same-group binary disagreement {disagree} / {len(tops)}';print(phrase);attest(phrase)
    for arm in ('F','S','both'):
        dist=Counter(t.total() for k,t in tops.items() if arm=='both' or arms[k]==arm)
        line=f'{arm} {[dist[u] for u in range(7)]} split {sum(dist[u] for u in range(1,6))} of {dist.total()}'
        print('Poem votes',line);attest(line)
    contrasts={}
    for pair in tests:
        x,y=pair;diffs=[]
        for arm in 'FS':
            bytext=[t[x]-t[y] for k,t in tops.items() if arms[k]==arm];h=Counter(bytext)
            z=F(sum(bytext),2*len(bytext));diffs.append(z)
            movement=(h[1]+h[2],h[0],h[-1]+h[-2]);hist=[h[i] for i in range(-2,3)]
            line=f'{x}-{y} {arm} vote difference histogram -2..+2 {hist} more/same/less texts '+ ' '.join(map(str,movement))+f' net votes {sum(bytext)} pp {pp(z)}'
            print(line);attest(line)
        contrasts[pair]=diffs[0]-diffs[1];assert contrasts[pair]==total[x][0]-total[y][0]
        if pair=='LR':assert f'lost {pp(diffs[0])[1:]} percentage points in top marks and the originals lost {pp(diffs[1])[1:]}' in brief and all(v<0 for v in diffs)
    exact(people,score);boots(a,people,contrasts)
    print('Exploratory only (registered output preserved).')
    real=set(ls['true'])
    for sel in ['all','S absent','S present']:
        sub=[t['seed'] for t in rows if t['panel']=='A' and (sel=='all' or (t['arm']=='S' and bool(real.intersection(t['text']))==(sel=='S present')))]
        n=2*len(sub);rates={g:sum(tops[s][g] for s in sub) for g in G}
        line=f'{sel} {len(sub)} distinct poems | '+' | '.join(f'{g} {v}/{n} ({pct(F(v,n))})' for g,v in rates.items())+f" | L-R {pp(F(rates['L']-rates['R'],n))} pp"
        print(line);attest(line)
        if sel!='S present':
            assert all(f'{rates[q]}/{n}' in brief for q in 'LR')
    exact(people,levels,True)
    return people


def panel_b(marks,groups):
    b=[v for v in marks if v.task=='B'];effects=[];bylist=[]
    print('Panel B (same returning sessions, secondary only)')
    for g,slots in groups.items():
        z=[]
        for t,display in [('true','true'),(g,'placebo')]:
            sub=[v for v in b if v.slot in slots and v.group==t];i,={v.slot for v in sub}
            z.append(card(sub,f'B after {g} {display} session {i}')[0])
        effects.append(z[0]-z[1]);attest(f'B true-minus-placebo gap after {g} {pp(effects[-1])} pp')
    for flag,name in [(True,'true'),(False,'placebo')]:
        group=[v for v in b if (v.group=='true')==flag]
        bylist.append(card(group,'B all '+name)[0]);print('B',name,'slots',sorted({v.slot for v in group}))
    delta=bylist[0]-bylist[1];assert delta==sum(effects)/len(effects)
    z=sum(effects[:2])/2
    line=f'Placebo contrast mean of 3 pairs {pp(delta)} pp | restricted to R,V prior (2 pairs) {pp(z)} pp'
    print('B paired gaps RVL',list(map(pp,effects)));print(line);attest(line)
    print('Real lists happen to occupy later launch slots on B. Pair allocation replays; no independent replication or control for all temporal variation/word salience.')


def distinguish(marks,data,lists):
    print('Classifiers and positive/decoy rules | conditional on balanced blocks, exact 2-sided around 50%.')
    def score(panel,chosen):
        a={row['seed']:row['arm'] for row in data if row['panel']==panel};n=len(a)
        blocks=defaultdict(list)
        for row in data:
            if row['panel']==panel:blocks[row['block']].append(row['seed'] in chosen)
        assert chosen<=set(a)
        tp=sum(a[k]=='F' for k in chosen);tn=sum(a[k]=='S' for k in a.keys()-chosen);correct=tp+tn
        # Distribution via a dynamic program over individual poem labels given # F assigned;
        # marginalize over correctness with the required F total after each block.
        pmf=Counter({0:1});mass=1
        for flags in blocks.values():
            stage={(0,score):ways for score,ways in pmf.items()}
            for call in flags:
                nxt=Counter()
                for (nassigned,h),weight in stage.items():
                    nxt[nassigned,h+int(not call)]+=weight
                    if nassigned<len(flags)//2:nxt[nassigned+1,h+int(call)]+=weight
                stage=nxt
            pmf=Counter({h:z for (k,h),z in stage.items() if k==len(flags)//2});mass*=math.comb(len(flags),len(flags)//2)
            assert pmf.total()==mass
        tail=sum(z for h,z in pmf.items() if abs(2*h-n)>=abs(2*correct-n));pv=F(tail,mass)
        line=f'correct {correct}/{n} ({pct(F(correct,n))}) F {tp}/{n//2} S {tn}/{n//2} p={float(pv):.6g} | F calls {len(chosen)}'
        return line,f'present F {tp}/{n//2} S {n//2-tn}/{n//2}'
    calls={}
    for who in ('generic','informed'):
        subset=[v for v in marks if v.task=='G' and v.group==who];slot,={v.slot for v in subset}
        calls[who]={v.seed for v in subset if v.score=='F'};line=f"{who} session {slot} "+score('A',calls[who])[0]
        print(line);attest(line)
    for g,ls in lists.items():
        for panel in 'AB':
            sub=[t for t in data if t['panel']==panel];hit={t['seed'] for t in sub if set(t['text'])&set(ls)}
            outcome,cnt=score(panel,hit);line=f'panel {panel} list {g} {cnt} | {outcome}';print(line);attest(line)
            if panel=='A' and g=='true':
                for name,call in calls.items():
                    line=f'agreement with rule {name} {len(sub)-len(call^hit)} of {len(sub)}';print(line);attest(line)


def delivery(brief):
    assert brief.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D117')
    assert re.findall('^## (.*)$',brief,re.M)==['Verified','What it means','Open questions']
    assert len((ROOT/'index_line.txt').read_text().splitlines())==1
    follow=js(ROOT/'followups.json');assert isinstance(follow,list) and len(follow)<=2 and all(set(row)=={'title','goal'} and all(isinstance(v,str) and v for v in row.values()) for row in follow)
    print('Followups schema valid:',len(follow),follow[0]['title'],'SHA',sha(ROOT/'followups.json'))
    print('Grep receipts: each token @ its contextual line in D117/output.txt. Includes identifiers and signed endpoints. The tag suffix in eim1 is metadata, checked against the issuing card instead.')
    # Explicit per-occurrence anchors avoid accepting accidental hits (dates, hashes,
    # identical percentages in unrelated rows, etc.). The minus signs on the first
    # two changes are verbalized as “lost” in the brief.
    links={'brief.md':{2:[None],4:[1],8:[106,107,116,116,116],10:[1,33,38,69,1,1,1],
           14:[87]*4,15:[93]*4,16:[99]*4,18:[38,118,119],20:[113,115,115,113,13,3,14,14,13,18],
           22:[39,130,131,132,132],24:[134,135,143,143,143],26:[35,35,36,1,37,38,34,74,74],30:[99,87,152,152,152]},
           'index_line.txt':{1:[1,38,99,87,116,116,116,135,134]},'followups.json':{4:[1]}}
    for name,positions in links.items():
        raw=(ROOT/name).read_text();seen=0
        for no,line in enumerate(raw.splitlines(),1):
            tokens=re.findall(r'[+-]?\d+(?:\.\d+)?(?:/\d+)?%?',line)
            hits=[]
            for token,j in zip(tokens,positions.get(no,[]),strict=True):
                if j is None:
                    assert 'daughter-eim1' in line and token=='1';continue
                pat=re.compile(r'(?<![0-9])'+re.escape(token)+r'(?![0-9])')
                assert pat.search(Report.splitlines()[j-1]),(name,no,token,j);seen+=1;hits.append(f'{token}@{j}')
            if hits:print(name,no,', '.join(hits))
        print(name,'tokens',seen,'missing 0')
    print('Context crosswalk to D117 output lines: title/rubric 1, 69, 82; main estimate 106-107, 113-119; design and sampling 29-45, 68-74; table 87, 93, 99; power 3-18; B 121-132; guessing 134-146; exploratory 149-154. Index uses the same estimands. No registered inference replaced.')


def main():
    marks,rows,ls=read_all()
    for filename,required in [('model.log','End weights unchanged:'),('power.log','exact power 0')]:
        text=Path(filename).read_text();assert required in text;print(text)
    brief=(ROOT/'brief.md').read_text()
    groups=panel_a(marks,rows,ls,brief)
    panel_b(marks,groups);distinguish(marks,rows,ls);delivery(brief)
    print('Repeat provenance pins')
    for name,digest in js(ROOT/'draw.json')['pins'].items():assert sha(ROOT/name)==digest
    print('All checked pins unchanged. Same-model raw-data recalculation, not an additional reading. No new readers. No D117 files changed by these scripts.')

if __name__=='__main__':
    assert __debug__ and Path.cwd()==Path(__file__).resolve().parent
    result=io.StringIO()
    with contextlib.redirect_stdout(result):main()
    Path('output.txt').write_text(result.getvalue())
    print(result.getvalue()[result.getvalue().index('Grep receipts:'):],end='')
    print('All assertions passed. output.txt',sha(Path('output.txt')))
