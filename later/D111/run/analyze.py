"""D111. dpy analyze.py, AFTER both human-readable answer sets are sealed.
Recomputes statistics from raw generation ledger + unaltered readers' responses, not joined.tsv.
"""
import sys
sys.dont_write_bytecode=True
from design import *
from readers import parse,check_design
import math,io,csv,runpy,contextlib,statistics
from collections import Counter
import torch

torch.set_num_threads(1)
assert P.cwd()==P(__file__).resolve().parent

def wilson(k,n):
    if not n: return math.nan,math.nan
    z=1.959964; q=k/n; d=1+z*z/n; c=(q+z*z/(2*n))/d; h=z*math.sqrt(q*(1-q)/n+z*z/(4*n*n))/d
    return c-h,c+h

def rate(k,n):
    lo,hi=wilson(k,n)
    return f'{k}/{n} = {100*k/n:.2f}% [{100*lo:.2f}, {100*hi:.2f}]' if n else '0/0 undefined'

def boot(d):
    if not d: return (math.nan,)*3
    x=torch.tensor(d,dtype=torch.float64)
    j=torch.randint(len(d),(10000,len(d)),generator=torch.Generator().manual_seed(0))
    b=x[j].mean(1).sort().values
    return x.mean().item(),b[250].item(),b[9749].item()

def estimate(d):
    v,l,h=boot(d)
    return f'{100*v:+.2f} pp [{100*l:+.2f}, {100*h:+.2f}]'

def mcnemar(a,b):
    m=a+b
    return min(1.,2*sum(math.comb(m,k) for k in range(min(a,b)+1))/2**m)

def history():
    assert sha(ARCH)==ARCHSHA
    earlier=[json.loads(s) for s in ARCH.read_text().splitlines()]
    prev=[(len(mask(on)),len(mask(cut))) for sh,seed,ok,on,cut in earlier if sh==1 and ok]
    n=sum(a!=b for a,b in prev); k=sum(b<a for a,b in prev)
    assert len(prev)==120 and (k,n)==(71,106) and round(sum(a+b for a,b in prev)/240)==V
    print('D34-reread historical, not fresh: shorter identifies CUT',rate(k,n),'equal',len(prev)-n)
    runpy.run_path('plan.py')

def audit():
    assert sha(WEIGHT)==SHA
    print('D111 / D34 P3 / D24 rubric / EIM-1 / runner-astra')
    print(P('generation.log').read_text().strip())
    print('Master seals (sha256, at; all contents rechecked)')
    locked={}
    for name in ['generation.lock','g.book.lock','grades.lock','i.book.lock','guesses.lock']:
        info=load_json(name); checkhashes(info['hash']); locked[name]=info['at']
        print(name,sha(name),info['at'])
    assert list(locked.values())==sorted(locked.values())
    assert load_json('i.book.lock')['hash']['grades.lock']==sha('grades.lock')
    assert load_json('g.book.lock')['hash']['key.json']==load_json('i.book.lock')['hash']['key.json']
    events=[]; sessions=[]
    for r in 'gi':
        for k in SHEETS:
            d=r+k; st=load_json(d+'.started'); en=load_json(d+'.ended')
            assert en['rc']==0 and st['stdin']=='/dev/null'
            assert st['command'][:15]==['agent-cli','-p','profile','chat','--oneshot','--ignore-user-config','-t','file','-m','gpt-6.3-astra','--provider','openai-codex','--reasoning','high','--in']
            assert P(st['command'][15]).name==d and st['command'][16:]==['-q','Read BRIEF.md and carry it out completely.']
            assert locked[r+'.book.lock']<=st['at']<en['at']<=locked['grades.lock' if r=='g' else 'guesses.lock']
            events.extend([(st['at'],1),(en['at'],-1)])
            session=re.search(r'^Session:\s+(\S+)',P(d+'.log').read_text(),re.M)
            if session: sessions.append(session.group(1))
            print('reader',d,'start',st['at'],'end',en['at'],'exit',en['rc'],'answers',[sha(P(d)/f'answer{i}.txt')[:12] for i in range(1,5)])
    count=peak=0
    for t,delta in sorted(events): count+=delta; peak=max(peak,count)
    assert count==0 and peak<=2 and len(list(P('.').glob('*.started')))==8
    assert len(set(sessions))==len(sessions)
    print('Readers: 4 grades + 4 forced identification, unique session banners',len(set(sessions)),'peak concurrent',peak,'gpt-6.3-astra via openai-codex high, file tools only, grades.lock precedes identification packets')
    allrows,views=read_candidates(); key=load_json('key.json'); check_design(key,views)
    print('Fresh consecutive seeds',START,'through',allrows[-1][0],'candidates',len(allrows),'excluded by divergence only',len(allrows)-len(views),'retained',len(views),'extended beyond 96 draws',sum(len(t)>97 for s,o,a,b in allrows for t in [a,b]))
    print('Assignment PASS: two cohorts of 96. Each reader 96 unique seeds = 48 R and 48 V, each page 12+12. Each format 24 CUT=A and 24 CUT=B per reader. All four side combinations 12 per cohort x assignment direction. Python random.Random(1113427).')
    for role in 'gi':
        for k in SHEETS:
            for f,txt in packets(key,views,k).items(): assert (P(role+k)/f).read_bytes()==txt.encode()
    print('All anonymous sheets match raw ledger, both masks and frozen mapping, including both phases: 384 seed-format presentations per phase, 768 displayed poems per phase.')
    return allrows,views,key

def decode(key,views):
    joined={}; questionable=[]; size=[]
    for k in SHEETS:
        grades,ids=parse('g',k),parse('i',k)
        for j,item in enumerate(key[k],1):
            s,f,c=item['seed'],item['fmt'],item['cut']
            ontext,cuttext=views[s][f]; a,b,choice,reason,cue=grades[j]; guess,why=ids[j]
            cut,on=(int(a),int(b)) if c=='A' else (int(b),int(a))
            hit=cue in ontext or cue in cuttext
            if not hit: questionable.append((k,j,cue))
            if not 2<=len(cue)<=8: size.append((k,j,cue))
            pref=(.5 if choice=='=' else int(c==choice))
            short=('tie' if len(cuttext)==len(ontext) else 'CUT' if len(cuttext)<len(ontext) else 'ON')
            assert (s,f) not in joined
            joined[s,f]=dict(seed=s,fmt=f,sheet=k,num=j,cut_side=c,on=on,cut=cut,top_delta=int(cut==2)-int(on==2),preference=choice,win=pref,reason=reason,cue=cue,cue_exact=int(hit),guess=guess,correct=int(c==guess),basis=why,short=short,lon=len(ontext),lcut=len(cuttext),ontext=ontext,cuttext=cuttext)
    assert len(joined)==N*2 and set(joined)=={(s,f) for s in views for f in 'RV'}
    print('Complete, internally consistent judgments: grades',2*len(joined),'preferences',len(joined),'forced guesses',len(joined),'exact text-cue copies',f'{len(joined)-len(questionable)}/{len(joined)}','nonexact',questionable,'outside requested excerpt length',size)
    buf=io.StringIO(); wt=csv.DictWriter(buf,fieldnames=list(next(iter(joined.values()))),delimiter='\t',lineterminator='\n')
    wt.writeheader(); wt.writerows(joined[x] for x in sorted(joined)); save('joined.tsv',buf.getvalue())
    print('joined.tsv sha256',sha('joined.tsv'))
    return [[joined[s,f] for s in sorted(views)] for f in 'RV']

def shorter(rows):
    unequal=[x for x in rows if x['short']!='tie']; m=len(unequal); k=sum(x['short']=='CUT' for x in unequal)
    tied=len(rows)-m; dec=[x for x in unequal if x['win']!=.5]
    print('  shorter = CUT',rate(k,m),'shorter = ON',m-k,'equal lengths',tied,'tie-half score',f'{k+tied/2:g}/{len(rows)} = {(k+tied/2)/len(rows):.2%}')
    print('  shorter guessed CUT',rate(sum((x['short']=='CUT')==x['correct'] for x in unequal),m),'shorter preferred',rate(sum((x['short']=='CUT')==x['win'] for x in dec),len(dec)))

def display(raw,fixed,allrows):
    print('\nBudgets: raw R=80 draws vs V=73 displayed code points including punctuation and /; V minus R.')
    for arm in ['on','cut']:
        a=[x[arm+'text'] for x in raw]; b=[x[arm+'text'] for x in fixed]; lens=list(map(len,a)); delta=[len(y)-len(x) for x,y in zip(a,b)]
        assert all(x.startswith(y) or y.startswith(x) for x,y in zip(a,b))
        print(arm.upper(),'R mean %.4f'%statistics.mean(lens),'min',min(lens),'max',max(lens),'V mean %.4f'%statistics.mean(map(len,b)),'V-R mean %+.4f'%statistics.mean(delta),'V shorter/same/longer',sum(d<0 for d in delta),delta.count(0),sum(d>0 for d in delta),'removed/added code points',-sum(d for d in delta if d<0),sum(d for d in delta if d>0))
        for f,ls in [('R',a),('V',b)]:
            print(' ',f,'slashes total',sum(t.count('/') for t in ls),'terminal slash',sum(t.endswith('/') for t in ls),'mean non-punctuation non-layout %.4f'%statistics.mean(sum(c not in '。，？！/' for c in t) for t in ls))
    print('R mean displayed across arms %.4f'%statistics.mean(x[y] for x in raw for y in ['lon','lcut']))
    accepted=[(a,b) for s,keep,a,b in allrows if keep]
    print('Internal ~ in raw draws ON / CUT',*[sum(pair[j][1:81].count('~') for pair in accepted) for j in (0,1)])
    for rows in [raw,fixed]:
        print(rows[0]['fmt'],'different slash counts within pair',sum(x['ontext'].count('/')!=x['cuttext'].count('/') for x in rows))
        shorter(rows)
    unchanged=sum(x['ontext']==y['ontext'] and x['cuttext']==y['cuttext'] for x,y in zip(raw,fixed))
    print('both texts identical between formats',unchanged,'at least one changed',N-unchanged)


def bar(rows):
    n=len(rows); f=rows[0]['fmt']; diff=[x['top_delta'] for x in rows]
    wins=sum(x['win']==1 for x in rows); decisions=sum(x['win']!=.5 for x in rows); hits=sum(x['correct'] for x in rows)
    print('\n',f,': D34 P3 | D24 2 reads well, 1 almost, 0 broken/stuck; ignore clipped last fragment',sep='')
    for a in ['on','cut']:
        nums=[sum(x[a]==m for x in rows) for m in [2,1,0]]
        print(a.upper(),'marks 2/1/0',*nums,'top',rate(nums[0],n))
    print('top-mark change CUT minus ON',estimate(diff),'gains',diff.count(1),'losses',diff.count(-1),'same',diff.count(0),'excludes -5 pp loss',boot(diff)[1]>-.05)
    print('preference CUT',rate(wins,decisions),'ON',decisions-wins,'ties',n-decisions,'reasons',dict(Counter(x['reason'] for x in rows)))
    print('prefer A among decisions',rate(sum(x['preference']=='A' for x in rows),decisions),'guess A',rate(sum(x['guess']=='A' for x in rows),n))
    print('forced identification CUT correct',rate(hits,n),'cue counts',dict(Counter(x['basis'] for x in rows)))
    lo,hi=wilson(hits,n); flag='HIGH' if lo>.5 else 'INVERSE' if hi<.5 else 'not flagged'
    _,glo,ghi=boot(diff); pref_hi=wilson(wins,decisions)[1]; first=glo>-.15; second=decisions>0 and pref_hi>=.5
    verdict='PASS' if first and second else ('CLEAR DEFEAT' if ghi<=-.15 or pref_hi<.5 else 'UNRESOLVED')
    print(f,'P3',verdict,'(lower > -0.15:',first,'decisions and preference upper >= 0.5:',second,') ID',flag)
    for k in SHEETS:
        sub=[x for x in rows if x['sheet']==k]
        print('  sheet',k,'n',len(sub),'ON/CUT top',*[sum(x[a]==2 for x in sub) for a in ('on','cut')],'CUT wins / ties / right IDs / reported length',sum(x['win']==1 for x in sub),sum(x['win']==.5 for x in sub),sum(x['correct'] for x in sub),sum(x['basis']=='l' for x in sub))
    return verdict,flag

def paired(raw,fixed):
    print('\nSeed-paired format contrasts (V minus R); exact two-sided McNemar and Holm at 0.05 on identification and preference.')
    pv={}
    for field in ['correct','win']:
        pairs=[(x[field],y[field]) for x,y in zip(raw,fixed) if .5 not in (x[field],y[field])]
        counts=Counter(pairs); chang=[v-r for r,v in pairs]
        p=mcnemar(counts[1,0],counts[0,1]); pv[field]=p
        print(field,'n',len(pairs),'both 0',counts[0,0],'R only',counts[1,0],'V only',counts[0,1],'both 1',counts[1,1],'agree',counts[0,0]+counts[1,1],'change',estimate(chang),f'p={p:.6f}')
    low,high=sorted(pv,key=pv.get); adj={low:min(1.,2*pv[low]), high:min(1.,max(2*pv[low],pv[high]))}
    print('Holm p: identification %.6f preference %.6f'%(adj['correct'],adj['win']))
    print('preference with ties half (all seeds)',estimate([y['win']-x['win'] for x,y in zip(raw,fixed)]))
    print('top-rate gap V minus R',estimate([y['top_delta']-x['top_delta'] for x,y in zip(raw,fixed)]))
    print('Descriptive strata: n; right guesses R,V; CUT preferences with half ties R,V; top gains minus losses R,V')
    for label,fn in [('R shorter '+h,lambda x,h=h:x['short']==h) for h in ('CUT','ON','tie')]+[('R reader '+h,lambda x,h=h:x['sheet'] in h) for h in ['a','b','c','d','ab','cd']]:
        pairs=[(x,y) for x,y in zip(raw,fixed) if fn(x)]
        print(' ',label,len(pairs),*[sum(pair[j][var] for pair in pairs) for var in ['correct','win','top_delta'] for j in [0,1]])
    for f,rows in [('R',raw),('V',fixed)]:
        sub=[x for x in rows if x['basis']=='l']
        print(f,'cited length: correct',rate(sum(x['correct'] for x in sub),len(sub)),'actual equal lengths among those',sum(x['lon']==x['lcut'] for x in sub))
    print('Additional sensitivity warning (hypothetical only): insensitive grader gives every poem mark 1, always A. Top change',estimate([0]*N),'preference',rate(sum(x['cut_side']=='A' for x in raw),N),'also passes P3.')

def main():
    allrows,views,key=audit(); history(); raw,fixed=decode(key,views)
    print('Proportions Wilson 95% z=1.959964. Differences 95% paired bootstrap, sorted seeds, torch 10000 draws seed 0 endpoints 250,9749. Seed uncertainty conditional on these readers; no random-reader inference.')
    display(raw,fixed,allrows)
    a,ar=bar(raw); b,br=bar(fixed); paired(raw,fixed)
    print('D111 P3 persistence:',{(True,True):'BOTH PASS',(False,True):'V ONLY',(True,False):'R ONLY',(False,False):'NEITHER'}[a=='PASS',b=='PASS'],'| R identification',ar,'| V identification',br)
    assert sha(WEIGHT)==SHA
    print('Weights SHA256 final unchanged',sha(WEIGHT))
    print('analyze.py sha256',sha('analyze-registered.py'))
    return raw,fixed


def sensitivity(raw,fixed):
    print('\nPost hoc: stress check, top-mark criterion only, NOT observed grades; illustration from observed text.')
    print('Original script analyze-registered.py and output-registered.txt; preceding lines reproduced byte-for-byte, original output SHA256',sha('output-registered.txt'))
    for rows in [raw,fixed]:
        floor=[-int(x['on']==2) for x in rows]
        print(rows[0]['fmt'],'stress: zero CUT top marks, actual ON; change',estimate(floor),'passes lower > -15 pp',boot(floor)[1]>-.15)
    print('First 3 accepted seeds, post hoc illustrations: fmt, lengths, last 18 code points from each display, judgments.')
    for a,b in list(zip(raw,fixed))[:3]:
        for x in (a,b):
            print(x['seed'],x['fmt'],'ON',x['lon'],x['ontext'][-18:],'CUT',x['lcut'],x['cuttext'][-18:],'winner',{0:'ON',.5:'=',1:'CUT'}[x['win']],'ID correct',x['correct'])
    print('Winners agree %d/%d; forced ID correct in both %d/%d.'%(sum(x['win']==y['win'] for x,y in zip(raw,fixed)),N,sum(x['correct']*y['correct'] for x,y in zip(raw,fixed)),N))
    print('Current analyze.py sha256',sha('analyze.py'),'weights unchanged',sha(WEIGHT))

if __name__=='__main__':
    assert sha('analyze-registered.py')=='fc89cdcb20333e0abe03020b6377ba5fd767263442805fdd5418f6b25bc4c295'
    assert sha('output-registered.txt')=='f577de8e2b7fdf7b2071ed6ed77dec12aa2bececa977044b198d081170bf355b'
    out=io.StringIO()
    with contextlib.redirect_stdout(out):
        raw,fixed=main()
        assert out.getvalue().encode()==P('output-registered.txt').read_bytes()
        sensitivity(raw,fixed)
    if P('output.txt').exists() and sha('output.txt')==sha('output-registered.txt'):
        with P('output.txt').open('ab') as f: f.write(out.getvalue().encode()[P('output-registered.txt').stat().st_size:])
    save('output.txt',out.getvalue()); print(out.getvalue(),end='')
