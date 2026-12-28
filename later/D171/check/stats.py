"""D171-v part 3. Evaluate every registered interval independently on the event ledger
which analyze.py checks against stock, then map the claims in the brief back to their estimators.
Run via dpy from this directory after the model steps have passed.
"""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import csv,gzip,math,json,re,traceback
from collections import defaultdict,Counter
from replay import here,src,check,cues,C,sha
import torch as t
t.set_num_threads(1)
dtype=t.float64
numPat=r'([+\-]\d+\.\d+)'
pat=re.compile(r'(\S+)='+numPat+r' \['+numPat+r', '+numPat+r'\]')
original=(src/'output.txt').read_text(); report=original.split('D171 COMPLETE PASS')[0]
intervals={}
for line in report.splitlines():
    found=list(pat.finditer(line))
    if not found:continue
    pref=line[:found[0].start()].rstrip()
    for q in found:
        name,x,lo,hi=q.groups();assert (pref,name) not in intervals
        intervals[pref,name]=[float(s) for s in (x,lo,hi)]
actual={}; errors=[]
fields='Z% J% dZ dJ L pair baseZ splitZ diff baseDiff splitDiff logZ logJ vs5Z vs5J winZ5 ratioPositive'.split()
core=['dZ','dJ','L']; arms=['V','M','Vraw','Mraw']

def resample(groups,data,seed,n=5000):
    # Explicit cluster totals and counts; sample complete clusters, not individual occurrences.
    indices=defaultdict(list)
    for ix,g in enumerate(groups):indices[g].append(ix)
    keys=sorted(indices);k=len(keys); x=t.as_tensor(data,dtype=dtype)
    assert len(x)==len(groups) and x.ndim==2 and x.isfinite().all()
    cluster=t.stack([x[indices[g]].sum(0) for g in keys]);size=t.tensor([len(indices[g]) for g in keys],dtype=dtype)
    rng=t.Generator().manual_seed(seed);vals=[]
    for i in range(0,n,200):
        b=min(200,n-i)
        picks=t.randint(0,k,(b*k,),generator=rng)+t.arange(b).repeat_interleave(k)*k
        freq=t.bincount(picks,minlength=k*b).view(b,k).to(dtype)
        vals.append((freq@cluster)/(freq@size).unsqueeze(1))
    ordered=t.cat(vals).sort(0).values
    quantiles=[]
    for pos in ((n-1)/80,79*(n-1)/80):
        base=int(pos); quantiles.append(ordered[base]+(pos-base)*(ordered[base+1]-ordered[base]))
    return t.stack([x.mean(0),*quantiles],1)

def record(labels,stats):
    for key,val in zip(labels,stats.tolist(),strict=True):
        assert key not in actual and key in intervals,key
        diff=max(abs(a-b) for a,b in zip(intervals[key],val)); errors.append(diff)
        assert diff<=5.00001e-8,(key,intervals[key],val,diff)
        actual[key]=val

def group(i):return int(i['histSeed'])
def get(r,a,key):return float(r[a+'_'+key])
def corevec(r):return [get(r,a,f) for a in arms[:2] for f in core]
def expand(x,y):return [i-j for i,j in zip(x,y,strict=True)]
def rank(v):return 'SUPPORTED' if min(q[1] for q in v)>0 else 'REFUTED' if min(q[2] for q in v)<=0 else 'UNRESOLVED'
def check_votes():
    votes={}
    for u,c in enumerate(cues):
        def read(name,key):return [actual[name.format(a=a),key] for a in arms[:2]]
        vote=read(f'HIGH {c} '+'{a}','dZ')+read(f'HIGH {c} '+'{a}','L')
        votes[c]=rank(vote)
        extra=read(f'DONOR {c} '+'{a} gap','L')
        transfer=read(f'CROSSED {c} '+'{a}','L')+read(f'CROSSED {c} '+'{a}','dZ')
        for s in [f'REGISTERED natural {c} Z vs J and positive Z={rank(vote)} Z vs top5 other Han={rank(read("RIVALS "+c+" {a}","vs5Z"))} positiveZ={rank(vote[:2])} positiveL={rank(vote[2:])}',f'REGISTERED donor {c} L gap {rank(extra)} vote+above donors {rank(vote+extra)}',f'REGISTERED transfer {c} {rank(transfer)}']:
            print(s);assert s in report
        for label in ['clamp','local']:
            v=read('ODDS '+c+' '+label+' {a} gap','L');outcome=('HIGHER' if all(s[1]>0 for s in v) else 'OPPOSITE' if all(s[2]<0 for s in v) else 'UNCERTAIN')
            msg=f'REGISTERED amplification {c} {label} {outcome}';print(msg);assert msg in report
    assert votes['不']==votes['我']=='REFUTED' and votes['相']=='SUPPORTED'
    print('D171 relative vote',votes,'shared false-alarm vote REFUTED')

def compute():
    assert 'Independent match, design, readout & donor verification PASS' in (here/'output.txt').read_text()
    print('\nIntervention checks passed; recomputing all registered percentile intervals directly from verified ledgers.')
    with gzip.open(src/'effects.tsv.gz','rt') as f:rows=list(csv.DictReader(f,delimiter='\t'))
    diag={int(r['histIndex']):r for r in rows if r['mode']=='0' and r['origCue']==r['endCue']}
    allX=[];groups=[]
    with gzip.open(src/'eligibility.tsv.gz','rt') as f:
        for i,r in enumerate(csv.DictReader(f,delimiter='\t')):
            if r['cue']=='相':
                groups.append(int(r['seed']));v=[]
                for a in arms[:2]:v+=[100*float(r[a+x]) for x in 'ZJ']+([get(diag[i],a,f) for f in core] if i in diag else [0.]*3)
                allX.append(v)
    record([(f'ALL 相 {a} n {len(groups)} poems {len(set(groups))}',s) for a in arms[:2] for s in fields[:5]],resample(groups,allX,171000))
    print('All natural 相 incl. zeros',len(groups),'poems',len(set(groups)),'M dZ,dJ',*[f'{x:+.4f}' for x in t.tensor(allX,dtype=dtype).mean(0).tolist()[7:9]])
    for u,c in enumerate(cues):
        sample=[r for r in diag.values() if r['origCue']==c];groups=list(map(group,sample))
        assert len(set(groups))>=64 and all(int(r['nDonors'])>0 for r in sample)
        print('\nNatural',c,'positive',len(sample),'distinct',len(set(groups)),'min',64,'donor coverage 100%')
        values=[];labels=[]
        for a in arms:
            for i,s in enumerate(fields if a in ('V','M') else fields[:5]):
                kind='HIGH' if i<5 else 'DECOMP' if i<11 else 'RIVALS'
                labels.append((f'{kind} {c} {a}',s));values.append([get(r,a,s) for r in sample])
        for s in ('direct','scale','copy'):
            labels.append((f'MECHANISM {c}',s));values.append([float(r[s]) for r in sample])
        record(labels,resample(groups,list(zip(*values)),171010+u))
        labels=[(f'DONOR {c} {a} {name}',s) for name in ('n97','others','gap','beat') for a in arms[:2] for s in core]
        vals=[]
        for r in sample:
            x=corevec(r); d=[get(r,a,'donor_'+s) for a in arms[:2] for s in core]
            b=[get(r,a,'beat_'+s) for a in arms[:2] for s in core];vals.append(x+d+expand(x,d)+b)
        record(labels,resample(groups,vals,171020+u))
        # Check every inserted cue on all natural highs, including paired contrasts.
        grid={(r['histIndex'],r['endCue']):corevec(r) for r in rows if r['mode']=='0' and r['origCue']==c};vals=[]
        for r in sample:
            x,y,z=[grid[r['histIndex'],dest] for dest in cues];vals.append(x+y+z+expand(y,x)+expand(z,x))
        labels=[(f'GRID {c} -> {name} {a}',s) for name in [*cues,'不-相','我-相'] for a in arms[:2] for s in core]
        record(labels,resample(groups,vals,171030+u))
        # Always use first high per matched poem; rows already in seed order as tested above.
        for kind,mode in enumerate(('clamp','local')):
            lows=sorted([r for r in rows if r['mode']==str(kind+2) and r['endCue']==c],key=lambda r:int(r['doseSeed']));assert len(lows)>=40
            vals=[]
            for r in lows:
                x=corevec(diag[int(r['doseIndex'])]); y=corevec(r);vals.append(x+y+expand(x,y))
            labels=[(f'ODDS {c} {mode} {a} {kind2}',s) for kind2 in ('high','lower','gap') for a in arms[:2] for s in core]
            record(labels,resample(range(len(lows)),vals,171050+u+10*kind))
            print(mode,len(lows),'mean gap L V,M',*[actual[f'ODDS {c} {mode} {a} gap','L'] for a in arms[:2]])
        if c!='相':
            # Check narrow tail decisions against a second, larger Monte Carlo bank only (not new data).
            v=[[get(r,a,'L') for a in arms[:2]] for r in sample]
            res=resample(groups,v,202612270+u,50000)
            print('MC sensitivity, 50000 draws at seed',202612270+u,'97.5% L V M',res.tolist())
            assert res[1,2]<0
    sets=defaultdict(list)
    for r in rows:
        if r['mode']=='1':sets[int(r['triple']),r['endCue']].append(corevec(r))
    assert all(len(v)==9 for v in sets.values());n=len(sets)//3;assert n>=40
    vals=[]
    for g in range(n):
        a,b,c=[t.tensor(sets[g,dest],dtype=dtype).mean(0).tolist() for dest in cues]
        vals.append(a+b+c+expand(b,a)+expand(c,a)+expand(b,c))
    labels=[(f'CROSSED {name} {a}',s) for name in [*cues,'不-相','我-相','不-我'] for a in arms[:2] for s in core]
    record(labels,resample(range(n),vals,171040))
    print('Reconstructed triple bootstrap:',n,'triples. All bootstrap panels 5000 draws, 97.5% marginal intervals.')
    print('Registered point-and-interval blocks reproduced',len(actual),'of',len(intervals),'; max abs error vs 7 decimals',max(errors))
    assert actual.keys()==intervals.keys(),intervals.keys()-actual.keys()
    check_votes();compare()

def compare():
    doc=(src/'brief.md').read_text();lines=doc.splitlines()
    def comp(line,items):
        z=lines[line-1];missing=[]
        for item in items:
            if item not in z:missing.append(item)
        print('brief line',line,'direct from full precision',*items,'differences',missing)
    def fmt(row,places):return [f'{v:+.{places}f}' for v in row]
    ratios=[];cross=[];donor=[];terms=[];base=[];compared=[]
    for i,c in enumerate(cues):
        for a in arms[:2]:
            prefix=f'HIGH {c} {a}'
            dz,dj=map(lambda s:actual[prefix,s][0],core[:2]);lr=actual[prefix,'L']
            comp(16+i*2+arms.index(a),[f'{dz:+.4f}',f'{dj:+.4f}',*fmt(lr,6)])
            print('vs leading 5',c,a,'log gains above rival average Z,J',*[actual[f'RIVALS {c} {a}',f] for f in ['vs5Z','vs5J']])
            print('shared and redistribution pp',c,a,*[actual[f'DECOMP {c} {a}',s] for s in ['baseZ','splitZ']]);print('raw L',lr)
            print('active gap',c,a,'dZ',actual[f'DONOR {c} {a} gap','dZ'],'L',actual[f'DONOR {c} {a} gap','L'])
            print('crossed',c,a,'dZ',actual[f'CROSSED {c} {a}','dZ'],'L',actual[f'CROSSED {c} {a}','L'])
            if a=='M':
                ratios.append(f'{100*math.expm1(lr[0]):+.3f}%');cross+=fmt([actual[f'CROSSED {c} {a}','L'][0]],6)
                if i:donor+=fmt([actual[f'DONOR {c} {a} gap','dZ'][0]],4)
                compared+=fmt([actual[f'DONOR {c} {a} gap','L'][0]],6)
                if not i: share=f"{100*actual['DECOMP 相 M','baseZ'][0]/dz:.1f}%"
                else:base+=fmt([actual[f'DECOMP {c} {a}',key][0] for key in ('baseZ','splitZ')],5)
        if i==1:terms+=fmt([actual['MECHANISM 不',key][0] for key in ('direct','scale')],6)
        if i==2:terms+=fmt([actual['MECHANISM 我','copy'][0]],6)
    comp(23,ratios+['2353',*fmt([actual['ALL 相 M n 2353 poems 1775',key][0] for key in ('dZ','dJ')],4),'0.146','0.068'])
    comp(27,['109',*cross]);comp(28,donor+compared)
    comp(29,fmt(actual['ODDS 我 clamp M gap','L'],6)+['109','137','101','210/1562'])
    comp(35,[f"{actual['HIGH 不 M',key][0]:.2f}%" for key in ('Z%','J%')]+base+[share]);comp(37,['5',*terms])
    comp(41,['55/109','0/109','21/137','0/137'])
    print('D171-v full precision check of table, matched and explanatory lines finished.')
    print('Verification script hashes',[(f,sha(here/f)) for f in ['replay.py','analyze.py','stats.py']]);assert json.loads((here/'source-snapshot.json').read_text())==[list(x) for x in check('FINAL')]
    print('All source pins unchanged. End statistical audit.')

if __name__=='__main__':
    with open('output.txt','a',buffering=1) as out:
        sys.stdout=out
        try:compute()
        except BaseException:traceback.print_exc(file=out);raise
