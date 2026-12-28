"""D160 replay and analysis. Run via campaign dpy analyze.py (no re-draw or reader calls)."""
import sys
sys.dont_write_bytecode=True
import csv, io, re, datetime, hashlib
from collections import Counter,defaultdict
from pathlib import Path as P
from premise import recheck,load_data,read,sha,js,views,mask,show,SIGNS,ST,FK,pins,stratum
from prepare import replay,verify,CELLS,ROLES,packets,checkpack
from estimates import group,fmt,intervals,verdict,boot,sharp,mainstats,placebo,sessions,Q,TARGET

def gates():
    print(P('stageA.txt').read_text(),end='');print('\nD160 Stage B: frozen arithmetic (planned 400 seeds, 200/H, 80% normal MDI, not achieved power)')
    power=P('power.txt').read_text().splitlines();print(power[0]);print('\n'.join(s for s in power if s.startswith('n=400 ')))
    for f in ['draw.json','grade.lock','released.json','guess.lock']:
        z=read(f);verify(z['files']);print(f,sha(f),z['time'],'codes',z.get('codes','-'))
    key,txt,fr=replay();eligible,previous,frame,alphabet=load_data();assert fr==frame
    recheck(eligible)
    print('analysis SHA256',sha('analyze.py'),'estimates',sha('estimates.py'),'PREREG',sha('PREREG.md'))
    events=[];lock=read('grade.lock')['time'];assert lock<read('released.json')['time']<read('guess.lock')['time']
    for role in ROLES:
        checkpack(role,key,txt)
        for p in key['people'][role]:
            f='logs/'+p['name'];start=P(f+'.start').read_text().strip();end,code=P(f+'.end').read_text().split()
            assert (end<lock if role=='grade' else start>lock) and end>=start
            events.extend([(start,1),(end,-1)])
    count=peak=0
    for t,delta in sorted(events):count+=delta;peak=max(count,peak);assert 0<=count<=2
    assert not count and len(events)==16
    print('PASS regenerated exact draw, 8 isolated packets (4 grades locked then 4 guesses), peak simultaneous',peak)
    chosen=set(key['chosen'][0]+key['chosen'][1]);assert not chosen&set.union(*previous)
    print('400 distinct seeds; prior overlap',len(chosen&set.union(*previous)),'1 view per seed per reader; each role all 4 views per seed')
    print('10 presentation blocks of 40 per reader; each block 5 per arm × display × H cell. PASS')
    print('H = would mask signs in either potential text. Population H=1',f'{2332}/{len(fr)}={100*Q:.2f}%','H=0',f'{3370}/{len(fr)}={100*(1-Q):.2f}%')
    print('sample stock/fork changed flags',sorted(Counter(stratum(fr[k]) for k in chosen).items()))
    for a in [0,1]:
        signs=Counter();blanks=0;hits=0
        for k in sorted(chosen):
            t=fr[k][a];ix=mask(fr[k]);blanks+=len(ix);lost=[show(t[i]) for i in ix if t[i] in SIGNS];signs.update(lost);hits+=bool(lost)
        print(('stock','fork')[a],'coverage sample U blanks',blanks,'P blanks',blanks-signs.total(),'signs restored',signs.total(),f'on {hits}/400 manuscripts',sorted(signs.items()))
    return key,txt,fr

def parse(key,txt,fr):
    rows={k:dict(seed=k,h=h,flags=list(map(int,stratum(fr[k]))),text=txt[k]) for h in range(2) for k in key['chosen'][h]}
    errors=[]
    for role in ROLES:
        letters='012' if role=='grade' else 'SF';n=0;exact=0
        for row in rows.values():
            for suffix in ('','ok','id','reader','witness'):row[role+suffix]=[None]*4
        for j,p in enumerate(key['people'][role]):
            d=P(p['name']);decisions=Counter();good=0
            for part in (1,2):
                lines=(d/f'answers{part}.txt').read_text().splitlines();seen=set();ids=[]
                for l in lines:
                    if not l.strip():continue
                    fields=l.strip().split(maxsplit=2)
                    assert len(fields)>=2 and fields[0].isdecimal() and len(fields[1])==1 and fields[1] in letters,(d,l)
                    i=int(fields[0]);z=fields[1];cue=fields[2].strip() if len(fields)==3 else ''
                    assert i not in seen and (part-1)*200<i<=part*200
                    seen.add(i);ids.append(i);k,h,q,c=p['book'][i-1];x=rows[k];assert x['h']==h
                    assert x.setdefault(role+'q',q)==q and x[role][c] is None
                    ok=2<=len(cue)<=5 and cue in x['text'][c]
                    if not ok:errors.append((role,j+1,i,cue,'bad length' if not 2<=len(cue)<=5 else 'not literal'))
                    x[role][c]=int(z) if role=='grade' else z;x[role+'ok'][c]=int(ok);x[role+'id'][c]=i
                    x[role+'reader'][c]=j;x[role+'witness'][c]=cue;good+=ok;decisions.update(z)
                assert ids==sorted(ids)
            print(f'{role} {j+1}: {p["name"]} IDs {decisions.total()}/400, exact witnesses {good}/400, responses {sorted(decisions.items())}')
            n+=decisions.total();exact+=good
        print(f'{role} total {n}/1600 exact witnesses {exact}/{n} errors {n-exact}')
    for error in errors:print('witness mismatch (kept)',error)
    for x in rows.values():
        x['top']=[int(v==2) for v in x['grade']];x['broken']=[int(v==0) for v in x['grade']]
        x['acc']=[int(v==CELLS[i][0]) for i,v in enumerate(x['guess'])];x['box']=box(x['text'])
    return list(rows.values())

def box(text):return [int(('F' if '□' in t else 'S')==cell[0]) for cell,t in zip(CELLS,text)]

def ledger(rows):
    f=io.StringIO();w=csv.writer(f,delimiter='\t',lineterminator='\n')
    w.writerow('seed H stock_change fork_change arm display visible grade_q grade_reader grade_id grade grade_cue grade_ok guess_q guess_reader guess_id guess guess_cue guess_ok correct box_rule_correct'.split())
    for x in sorted(rows,key=lambda r:r['seed']):
        for i,(arm,display) in enumerate(CELLS):
            row=[x['seed'],x['h'],*x['flags'],('stock' if arm=='S' else 'fork'),display,x['text'][i]]
            for role in ROLES:
                reader=x[role+'reader'][i];row.extend([x[role+'q'],None if reader is None else reader+1,x[role+'id'][i],x[role][i],x[role+'witness'][i],x[role+'ok'][i]])
            w.writerow(row+[x['acc'][i],x['box'][i]])
    path=P('ledger.tsv');data=f.getvalue().encode()
    if path.exists():assert path.read_bytes()==data
    else:path.write_bytes(data)
    print('ledger.tsv SHA256',sha(path),'rows',len(rows)*4)

def table(rows,role,metric):
    use=defaultdict(list);excluded=set()
    for x in rows:
        if None in x[role]:excluded.add((x['h'],x[role+'q']))
    for x in rows:
        if (x['h'],x[role+'q']) not in excluded:use[x['h']].append(x)
    print('missing quartets',role,len(excluded),sorted(excluded))
    for h in (0,1):
        print('H=',h,'cells (grade counts in 0/1/2 order or correct guesses)')
        for i,c in enumerate(CELLS):
            z=[x[metric][i] for x in use[h]];hist=Counter(x[role][i] for x in use[h]);supp=[hist[v] for v in (range(3) if role=='grade' else 'SF')]
            print(f'  {c}: {supp} {sum(z)}/{len(z)} {sum(z)/len(z)*100:.2f}%')
        for i,d in enumerate('UP'):
            a,b=[sum(x[metric][j] for x in use[h]) for j in (i,i+2)]
            print(f'  {d} {a+b}/{2*len(use[h])} {(a+b)/(2*len(use[h]))*100:.2f}% gap={(b-a)/len(use[h])*100:+.2f} pp')
    return len(excluded)

def sensitivity(rows,metric,role,keys):
    clean=group(rows,metric,role,True)
    for k in keys:
        print('witness clean only',k,'quartets by H',list(map(len,clean[k])),fmt(intervals(clean[k])))
    sessions(rows,metric,role)

def report(rows,fr):
    print('\nD24 grades. SU stock union, SP stock preserve, FU fork union, FP fork preserve.')
    print('Y=1 iff grade 2. Intervals 95% normal, SE on 4-seed quartet means, 50 quartets per H before exclusions.')
    nmiss=table(rows,'grade','top');a=group(rows,'top','grade')
    print('Ug/Pg=fork minus stock. S/F=preserve minus union. D=F-S. S0/F0/D0 use known zeros on byte-identical views. Percent or pp.')
    mainstats(a)
    print('H1 arm-specific conditions, 95% quartet ratio intervals; small cells descriptive')
    placebo(rows)
    print('primary estimator, efficient frame D0',fmt(intervals(a['D0'])))
    print('primary H1',fmt(intervals(a['D0'],(0,1))))
    print('unrestricted H0 negative control',fmt(intervals(a['D'],(1,0))),f'exact sign randomization p={sharp(a["D"][0]):.6f}')
    print('quartet bootstrap 20000 seed=16027 percentile 95%:')
    for k in ('D0','D'):
        print(k,'frame',boot(a[k]),'H1',boot(a[k],(0,1)))
        print('decision',k,*verdict(intervals(a[k])))
    p=intervals(a['D'],(1,0));print('H0 grade placebo flag:',p[1]>0 or p[2]<0,'over 5% quartets missing:',nmiss>5)
    print('unrestricted vs efficient decisions differ:',verdict(intervals(a['D']))!=verdict(intervals(a['D0'])))
    sensitivity(rows,'top','grade',('D0','D'))
    print('secondary: broken pp');mainstats(group(rows,'broken','grade'),secondary=True)
    print('secondary: mean grade');mainstats(group(rows,'grade','grade'),secondary=True,scale=1)
    print('\nPostlock arm accuracy. S=stock F=fork. Raw guesses [S,F]. A=Pacc−Uacc, A0 known zeros. Chance 50.00%.')
    table(rows,'guess','acc');b=group(rows,'acc','guess');mainstats(b,leak=True)
    print('classifier accuracy change bootstrap frame',boot(b['A']),'H1',boot(b['A'],(0,1)))
    sensitivity(rows,'acc','guess',('A','A0'))
    print('\nAny □ -> fork else stock (fixed, no training); sample applying classifier quartets')
    m=group(rows,'box','guess');mainstats(m,leak=True)
    print('Exhaustive box-rule accuracy, no CIs: frame is fixed')
    pop=defaultdict(list)
    for k,v in fr.items():
        bs=box(views(v));assert bs[0]+bs[2]==1
        pop['H0' if stratum(v)=='00' else 'H1'].append(bs);pop['all'].append(bs)
    for name in ('H0','H1','all'):
        n=len(pop[name]);su,sp,fu,fp=map(sum,zip(*pop[name]));assert su+fu==n
        print(f'{name} n={n} SU {su}/{n} SP {sp}/{n} FU {fu}/{n} FP {fp}/{n}; U {su+fu}/{2*n} {100*(su+fu)/(2*n):.2f}%, P {sp+fp}/{2*n} {100*(sp+fp)/(2*n):.2f}%, gain {100*(sp+fp-su-fu)/(2*n):+.2f} pp')
    print('No tuning. No human readers. No direct intact-text arm in D160. Original and fork SHA256 rechecked:')
    pins();print('stock',sha(ST),'fork',sha(FK),'unchanged PASS')

def main():
    key,txt,fr=gates();print('\nReader receipt audit')
    rows=parse(key,txt,fr);ledger(rows);report(rows,fr)
    print('D160 analysis complete.')
if __name__=='__main__':main()
