"""Independent D121-v aggregate and reporting audit. Run with dpy after replay.py.
Rebuild the four tests from independently scored cells and observed continuations.
No worker Python files are executed. All comparisons use unrounded inputs.
"""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import math, statistics, re, itertools, csv, json, gzip, hashlib, datetime
from contextlib import redirect_stdout
from collections import defaultdict

R=Path('../20261227-burn-D121'); W=Path('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')
orig=(R/'output.txt').read_text(); log=(R/'local.log').read_text(); plog=(R/'pages.log').read_text()
lines=orig.splitlines()
sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
mean=statistics.fmean; z=2.498
check_count=0; decisions=[]
def receipt(s,where=orig,display=True):
    global check_count
    assert s in where,('receipt missing',s)
    check_count+=1
    if display: print(s)

def ci(a):
    x=mean(a); se=math.sqrt(math.fsum((t-x)**2 for t in a)/(len(a)*(len(a)-1)))
    return x,x-z*se,x+z*se,se

def scale(a,c): return [x*c for x in a]
def diff(a,b,c=1): return [x-c*y for x,y in zip(a,b,strict=True)]
def six(name,v,section=orig,display=False):
    x,l,h,s=ci(v); row=f'{name:43s} {x:.6f} [{l:.6f}, {h:.6f}] SE {s:.6f}'
    receipt(row,section,display)

def show(name,v,percent=False,signed=True,place=4):
    x,l,h,s=ci(scale(v,100 if percent else 1)); spec=('+' if signed else '')+'.'+str(2 if percent else place)+'f'; unit='%' if percent else ''
    receipt(f'{name} {x:{spec}}{unit} [{l:{spec}}, {h:{spec}}]')

def ratio(name,v,d):
    # Explicit paired covariance, not an average of within-poem ratios.
    a,b=mean(v),mean(d); ratio=a/b; n=len(v)
    se=math.sqrt((statistics.variance(v)+ratio*ratio*statistics.variance(d)-2*ratio*statistics.covariance(v,d))/n)/abs(b)
    receipt(f'{name} {ratio*100:.2f}% [{(ratio-z*se)*100:.2f}, {(ratio+z*se)*100:.2f}]')

def call(name,v,sign):
    m,l,h,se=ci(v); assert sign in (-1,1)
    verdict='SUPPORTED' if min(sign*l,sign*h)>0 else ('REFUTED' if max(sign*l,sign*h)<0 else 'UNRESOLVED')
    six(name,v,orig,True); receipt('DECISION '+name+' '+verdict); decisions.append(verdict)
    # Approximate separation from boundary needed for 80% power under fixed observed variance (sensitivity, not prospective power).
    detectable=(z+statistics.NormalDist().inv_cdf(.8))*se
    print('  paired n',len(v),'SD %.6f'%(se*math.sqrt(len(v))),'approx 80%% detectable distance %.6f'%detectable,'z relative to bar %.4f'%(m/se))
    # Deterministic sensitivity, not a fifth vote: calculate the most adverse leave-one-out limits.
    n=len(v); var=se*se*n; lowmax=-math.inf; himin=math.inf; lmin=math.inf; hmax=-math.inf
    for x in v:
        a=m+(m-x)/(n-1); se1=math.sqrt(((n-1)*var-(x-m)*(x-a))/((n-1)*(n-2)))
        lowmax=max(lowmax,a-z*se1); himin=min(himin,a+z*se1); lmin=min(lmin,a-z*se1); hmax=max(hmax,a+z*se1)
    print('  descriptive leave-one-seed-out: lower endpoint range %.6f..%.6f, upper %.6f..%.6f'%(lmin,lowmax,himin,hmax))

def provenance():
    print('D121-v same-model independent implementation check, not a fresh-sample replication')
    print('D121 run 20261227-burn-D121; verification run 20261227-burn-D121-v')
    assert sha(R/'output.txt')=='dd6cb11295393a6d69dfe82f517fea0e7c2e1b7c24516d3bcb2b1b49cce9dba6'
    assert sha(R/'output.txt') in (R/'verify.txt').read_text()
    print('worker output.txt',sha(R/'output.txt'))
    pins='PREREG.md engine.py forks.py pages.py statistics121.py analyze.py digest.py NOTES.md writer.log local.log pages.log forks.jsonl.gz rollouts.jsonl.gz local.tsv rolls.tsv sites.tsv poem.txt'.split()
    paths=[R/x for x in pins]+[Path('../20261225-wave7-D53/poems.jsonl.gz'),Path('../20261225-burn-D74/stock.txt'),Path('../20261225-burn-D74/cut.txt'),W]
    for path in paths:
        receipt(sha(path),orig,False)
        if path.suffix=='.log': receipt(path.read_text(),orig,False)
    print('hashes in source verified',len(paths),'and 3 component logs literal in output')
    lock=sha(R/'PREREG.md'); print('D121 prereg',lock,'occurrences',orig.count(lock))
    assert orig.count(lock)>=8 and orig.count(sha(W))>=8
    for key in ['PREREG.md','engine.py','writer.log','rollouts.jsonl.gz','local.log','pages.log','NOTES.md','brief.md']:
        stamp=(R/key).stat().st_mtime
        print('mtime',key,datetime.datetime.fromtimestamp(stamp).astimezone().isoformat(timespec='seconds'))
    assert (R/'PREREG.md').stat().st_mtime<(R/'engine.py').stat().st_mtime<(R/'rollouts.jsonl.gz').stat().st_mtime
    for key in ('brief.md','index_line.txt','followups.json'):
        doc=(R/key).read_text(); nums=re.findall(r'[+-]?\d+(?:\.\d+)?',doc)
        missing=[s for s in nums if s not in orig]
        print(key,sha(R/key),'numeric tokens',len(nums),'missing from original output',missing); assert not missing
        if key=='brief.md':
            assert all(heading in doc for heading in ('tags: [daughter-eim1, brief, runner-astra]','## Verified','## What it means','## Open questions'))
        elif key=='index_line.txt': assert len(doc.splitlines())==1
        else:
            q=json.loads(doc); assert isinstance(q,list) and 0<len(q)<=2 and all(set(v)=={'title','goal'} and all(isinstance(s,str) and s for s in v.values()) for v in q)
            print('followups valid',len(q),q[0]['title'])
    replay=Path('replay.log').read_text(); assert 'FULL REPLAY PASS' in replay; print(replay)
    assert sha(W) in replay and sha(Path('PREREG.md')) in replay
    print('Ablation L1H0 only. Site intervention restores stock history; free policies preserve modified keys. No model data written.')
    print('Four contrasts; 98.75% normal intervals. Rounded z',z,'unrounded',statistics.NormalDist().inv_cdf(1-.05/8))
    print('Planning check: D74 99%% page [0.09208,0.20808] n=2048 implies SD %.4f; SE at 4096 %.5f; quarter of 0.14806 %.6f'%((.20808-.09208)*math.sqrt(2048)/5.152,(.20808-.09208)*math.sqrt(2048/4096)/5.152,.14806/4))

def metrics(p,q,d,uniforms,tails):
    m={'p_stock':p,'p_cut':q,'delta_p':q-p,'TV_cond':d,'abs_delta':abs(p-q)}
    m['actual_break_change']=mean(int(u<q)-int(u<p) for u,_ in uniforms)
    for key,fun in [('count',lambda v:v.count('愛你')),('any',lambda v:int('愛你' in v)),('short',lambda v:v[:8].count('愛你'))]:
        est=defaultdict(float)
        for (a,b),run in zip(uniforms,tails,strict=True):
            x=list(map(fun,run)); h=x[0]; g=x[1]+d*(x[2]-x[1]); vals={'force~':h,'force_g0':g,'g0_minus_~':g-h}
            for i,rate in enumerate((p,q)):
                for j in range(2):
                    w=(rate,(1-rate)*(1-d),(1-rate)*d)
                    vals['f%d%d'%(i,j)]=math.fsum(v*t for v,t in zip(w,(h,x[1],x[2+j])))
                vals['literal%d%d'%(i,i)]=x[0 if a<rate else 1 if b<1-d else i+2]
            for label,A,B in [('closure_delta','f10','f00'),('closure_g1','f11','f01'),('nonclosure','f11','f10'),('full','f11','f00'),('literal_full','literal11','literal00')]: vals[label]=vals[A]-vals[B]
            for tag,v in vals.items(): est[key+'_'+tag]+=v/len(tails)
        m.update(est)
    return m

def local():
    print('\nA. local experiment, all cells checked from re-scored laws and paired branch text')
    with open('site_laws.jsonl') as f: laws={(i,g):(a,b,c) for i,g,a,b,c in map(json.loads,f)}
    with open(R/'local.tsv') as f: tsv={(int(row['pair']),int(row['mode'])):row for row in csv.DictReader(f,delimiter='\t')}
    data={}; worst=0
    with gzip.open(R/'forks.jsonl.gz','rt') as f:
        for r,g,seed,p,q,d,u,seq in map(json.loads,f):
            key=r,g; true=laws[key]; row=tsv[key]; vals=metrics(*true,u,seq)
            assert set(vals)==set(row)-{'pair','mode'} and key not in data
            worst=max(worst,max(abs(val-float(row[name])) for name,val in vals.items())); data[key]=vals
    assert data.keys()==tsv.keys()==laws.keys() and worst<1e-10
    print(len(data),'site rows;',len(data[0,0]),'derived fields per site; worst error',worst)
    n=len(data)//2; paired=[]
    with open(R/'sites.tsv') as f: st=list(csv.DictReader(f,delimiter='\t',quoting=csv.QUOTE_NONE))
    earlier=sum(json.loads(row['casePrefixJSON']).count('愛你')>1 for row in st); final=sum(int(row['t'])==80 for row in st)
    assert n==len(st); receipt(f'First events {n} in 4096 including final position {final} earlier non-period 愛你 at site {earlier}')
    receipt(f'Matched exact position and stanza age {n} unmatched 0 unique source seeds {2*n}')
    for g,label in enumerate(('first 愛你。','control 。')):
        context=log.split('A arm '+label+' n ')[1].split('A ')[0]
        d={k:[data[r,g][k] for r in range(n)] for k in data[0,0]}; paired.append(d)
        receipt(f'A arm {label} n {n} 32 draws, short=8, 2 repetitions')
        receipt('p_cut < p_stock %d p_cut > p_stock %d'%(sum(a<0 for a in d['delta_p']),sum(a>0 for a in d['delta_p'])),context)
        for name,v in d.items(): six(name,v,context,name=='count_literal_full')
        for k in ('p_stock','p_cut','any_f00','any_f10','any_f11'): show(k,d[k],True,False)
        for k in ('count_force~','count_force_g0','count_f00','count_f10','count_f11'): show(k,d[k],False,False)
        for k in ('count_closure_delta','short_closure_delta','count_full','count_nonclosure','count_closure_g1'): show(k,d[k])
        show('count_closure_delta per 100',scale(d['count_closure_delta'],100),place=2)
        if g==0:
            call('i first-site closure F10-F00 > 0',d['count_closure_delta'],+1)
            call('ii first-site total F11-F00 > 0',d['count_full'],+1)
            assert mean(d['short_closure_delta'])>mean(d['count_closure_delta'])/2>0
            print('followup premise: short-window change divided by full-window change (descriptive) %.5f'%(mean(d['short_closure_delta'])/mean(d['count_closure_delta'])))
    print('A age/position matched, first-site minus other period:')
    for k in ('delta_p','count_closure_delta','count_full','count_nonclosure','count_g0_minus_~','any_closure_delta','short_closure_delta'):
        six(k,diff(paired[0][k],paired[1][k]),log.split('A matched case minus control')[1],True)

def shapley(base,off):
    # Permute the three factors directly; no reuse of the worker's score formula.
    result=[0.,0.,0.]
    for seq in itertools.permutations([0,1,2]):
        state=[False]*3; before=base[0]
        for k in seq:
            state[k]=True; now=(off if state[0] else base)[state[1]+state[2]*2]
            result[k]+=(now-before)/6; before=now
    return result

def marginal(row,edges): return mean(row[b]-row[a] for a,b in edges)
def policies(rows):
    r={'S':[(0,3),(4,7)],'E':[(0,4),(3,7)],'C':[(i,i+1) for i in range(0,8,2)],'R':[(i,i+2) for i in (0,1,4,5)],'Pre':[(0,8),(9,7)],'Post':[(0,9),(8,7)]}
    return {k:[marginal(row,edges) for row in rows] for k,edges in r.items()}

def whole():
    print('\nB. free experiment; counts from token text; expected effects from new forward pass')
    names='none C R S E EC ER all Pre Post'.split()
    with open('scored.jsonl') as f: new=list(map(json.loads,f))
    with gzip.open(R/'rollouts.jsonl.gz','rt') as f: old=list(map(json.loads,f))
    assert len(old)==len(new)==4096
    raw=[]; scores=[]; boundary=[]; closed=[]; earlier=anypair=0; three=[]; dif=[]; mixed=0
    for ix,((seed,base,off,score),(s,*poems)) in enumerate(zip(new,old,strict=True)):
        assert seed==s==121000001+ix
        raw.append([p.count('愛你') for p in poems]); scores.append(score)
        boundary.append([p[:-1].count('愛你。') for p in poems]); closed.append([p.count('愛你。~') for p in poems])
        a,b=poems[0],poems[7]; first=min((p.index('愛你') for p in (a,b) if '愛你' in p),default=None)
        if first is not None: anypair+=1; earlier+=a[:first]!=b[:first]
        for i,j in [(0,1),(2,3),(4,5),(6,7)]:
            p,q=poems[i],poems[j]
            if p==q: continue
            mixed+=1; k=next(k for k in range(len(p)) if p[k]!=q[k]); assert p[:k].endswith('愛你。') and '~' in (p[k],q[k])
        for i,j in [(0,9),(7,8)]:
            p,q=poems[i],poems[j]; k=p.find('愛你'); assert p==q if k<0 else p[:k+2]==q[:k+2]
        phi=shapley(base,off); three.append(phi); dif.append(off[3]-base[0]); assert abs(phi[0]-score[7]+score[0])<1e-10 and abs(sum(phi)-dif[-1])<1e-10
    receipt(f'strictly earlier mismatch when either had 愛你 {earlier}/{anypair} {100*earlier/anypair:.2f}%')
    print('C-only first divergences checked ~ vs non-~ at qualifying steps',mixed)
    for j,name in enumerate(names):
        counts=[x[j] for x in raw]; n=sum(x[j] for x in boundary); closed_n=sum(x[j] for x in closed); per=mean(x[j] for x in scores); yes=sum(k>0 for k in counts)
        receipt(f'{name} {mean(counts):.4f} {100*yes/len(counts):.2f}% {100*closed_n/n:.2f}% {per:.4f}')
        print('  raw, ever, break denominator, numerator:',sum(counts),yes,n,closed_n)
    C=lambda mat,i,j:[a[i]-a[j] for a in mat]
    show('observed all - none',C(raw,7,0)); show('observed S alone',C(raw,3,0)); show('observed E alone',C(raw,4,0))
    show('observed additional repeats',[max(0,a[7]-1)-max(0,a[0]-1) for a in raw]); show('expected all - none',dif)
    page,entry,completion=list(zip(*three)); six('select 愛',entry,plog,True); six('complete 你',completion,plog,True); six('page',page,plog,True)
    six('observed minus expected change',diff(C(raw,7,0),dif),plog,True); show('page',page); ratio('page / expected',page,dif)
    assert ci(page)[1]>0
    for which,mat in [('OBSERVED',raw),('PAGE',scores)]:
        delta=C(mat,7,0); parts=policies(mat); ctxt=plog.split('B two-way effects: '+which)[1].split('B two-way effects:')[0]
        for k,v in parts.items():
            six('attribution '+k,v,ctxt)
            if which=='PAGE': show('page '+k,v); ratio(k+' / page',v,page)
        for k,j,y in [('S','E',delta),('Pre','Post',delta),('C','R',parts['S'])]:
            assert max(abs(x+v-b) for x,v,b in zip(parts[k],parts[j],y))<1e-10
        for label,a,b in [('S alone',3,0),('S after E',7,4),('E alone',4,0),('E after S',7,3),('C alone',1,0),('C after R',3,2),('C after E',5,4),('C after E,R',7,6),('Pre alone',8,0),('Pre after Post',7,9),('Post alone',9,0),('Post after Pre',7,8)]: six(label,C(mat,a,b),ctxt)
    quarter=diff(parts['C'],page,.25); half=diff(parts['Pre'],page,.50)
    receipt(f'Substantial bar 25% of new page {mean(page)/4:.6f}; majority bar 50% {mean(page)/2:.6f}')
    show('C less quarter',quarter); show('Pre less half',half)
    call('iii C - 0.25 page < 0',quarter,-1); call('iv Pre - 0.50 page > 0',half,+1)
    print('Post hoc only, compared against the marked addendum:')
    show('Post minus S (S also cut, Pre intact)',C(scores,9,3)); show('E minus Pre (S intact, Pre also cut)',C(scores,4,8))

def main():
    provenance(); local(); whole()
    sup=decisions.count('SUPPORTED'); un=decisions.count('UNRESOLVED'); total=len(decisions); assert total==4
    receipt(f'D121 {sup}/{total} SUPPORTED {un}/{total} UNRESOLVED'); receipt(f'SUPPORTED {sup} REFUTED {total-sup-un} UNRESOLVED {un}')
    print('receipt comparisons passed',check_count)
    print('Scope: matched within-seed draws; text not carried cut state after A. Distinct local and all-site interventions. No unique path or majority inferred. Rounding and signs checked. Power only for the stated decision boundaries; iv remains open.')
    print('Sources pinned at completion:',sha(R/'output.txt'),sha(R/'PREREG.md'),sha(W))
    assert sha(R/'output.txt')=='dd6cb11295393a6d69dfe82f517fea0e7c2e1b7c24516d3bcb2b1b49cce9dba6' and sha(W) in orig
    print('Verifier scripts',sha(Path('replay.py')),sha(Path('audit.py')))
    print('AUDIT CHECKS PASS')
if __name__=='__main__':
    with open('output.txt','w',buffering=1) as f,redirect_stdout(f): main()
    print('audit complete, output.txt',sha(Path('output.txt')))
